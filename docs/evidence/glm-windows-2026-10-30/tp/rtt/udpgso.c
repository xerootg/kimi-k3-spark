// udpgso: UDP ping-pong where a message larger than one datagram is sent with ONE send() using UDP_SEGMENT
// (kernel/NIC GSO splits it into MTU-sized datagrams) and received with UDP_GRO (kernel coalesces the burst into
// few recv() calls). Compare with udppp, which sends and receives every datagram separately.
// Framing: every segment (each -m bytes of the message, last one shorter) starts with {seq, total, offset}, written
// into the send buffer at each segment boundary before the single sendmsg(). The receiver walks each recv() result in
// -m strides (GRO hands back several segments in one call), keeps only segments whose seq is the one it waits for,
// and marks each offset seen once, so a late or duplicated segment of another round never completes a message.
// Both sides must use the same -m.
//
//   udpgso serve PORT [opts]
//   udpgso client HOST PORT SIZE N [opts]
// opts: -S spin (nonblocking recv loop)   -L US cpu_dma_latency   -C CPU pin   -m B segment payload (default 1472)
//       -p PORT client source port   -d N discard first N rounds (200)   -t MS round timeout (200)   -G off: no UDP_GRO
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <netinet/in.h>
#include <netinet/udp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#ifndef UDP_SEGMENT
#define UDP_SEGMENT 103
#endif
#ifndef UDP_GRO
#define UDP_GRO 104
#endif

static int spin, cpu = -1, lat_us = -1, seg = 1472, discard = 200, timeout_ms = 200, sport, gro = 1;
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

static void tune(int fd) {
    if (cpu >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); if (sched_setaffinity(0, sizeof s, &s)) perror("affinity"); }
    if (lat_us >= 0) { int lf = open("/dev/cpu_dma_latency", O_WRONLY); int32_t v = lat_us; if (lf < 0 || write(lf, &v, sizeof v) != sizeof v) perror("cpu_dma_latency"); }
    int sz = 4 << 20; setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz); setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
    if (gro && setsockopt(fd, IPPROTO_UDP, UDP_GRO, &gro, sizeof gro)) perror("UDP_GRO");
    if (spin) fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
}

#define HDR 12
#define MAXSEG 4096   // segments per message; 1 << 16 bytes / smallest useful -m

// send one message of `total` bytes with one sendmsg(); segmented by the kernel if it exceeds one segment
static int send_msg(int fd, char *buf, uint32_t seq, uint32_t total, struct sockaddr_in *to) {
    for (uint32_t off = 0; off < total; off += seg) { memcpy(buf + off, &seq, 4); memcpy(buf + off + 4, &total, 4); memcpy(buf + off + 8, &off, 4); }
    struct iovec iov = { buf, total };
    char cbuf[CMSG_SPACE(sizeof(uint16_t))];
    struct msghdr m = { .msg_name = to, .msg_namelen = to ? sizeof *to : 0, .msg_iov = &iov, .msg_iovlen = 1 };
    if (total > (uint32_t)seg) {
        m.msg_control = cbuf; m.msg_controllen = sizeof cbuf;
        struct cmsghdr *c = CMSG_FIRSTHDR(&m); c->cmsg_level = SOL_UDP; c->cmsg_type = UDP_SEGMENT; c->cmsg_len = CMSG_LEN(sizeof(uint16_t));
        uint16_t gs = seg; memcpy(CMSG_DATA(c), &gs, sizeof gs);
    }
    for (;;) { ssize_t r = sendmsg(fd, &m, 0); if (r >= 0) return 0; if (errno != EAGAIN && errno != EINTR) { perror("sendmsg"); return -1; } }
}

// one recv() worth of bytes; returns len, 0 on timeout (deadline > 0), exits on error. Spinning sockets are
// non-blocking and loop; blocking sockets wait in poll() for what is left of the deadline.
static ssize_t rx(int fd, char *buf, size_t cap, struct sockaddr_in *from, double deadline) {
    for (;;) {
        if (!spin && deadline > 0) {
            double left = deadline - now_us();
            if (left <= 0) return 0;
            struct pollfd pfd = { fd, POLLIN, 0 };
            int pr = poll(&pfd, 1, (int)(left / 1000.0) + 1);
            if (pr == 0) return 0;
            if (pr < 0) { if (errno == EINTR) continue; perror("poll"); exit(1); }
        }
        socklen_t fl = sizeof *from;
        ssize_t r = recvfrom(fd, buf, cap, 0, (struct sockaddr *)from, &fl);
        if (r >= 0) return r;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { perror("recv"); exit(1); }
        if (deadline > 0 && now_us() > deadline) return 0;
    }
}

// receive one whole message for `want_seq` (0 = any; sets *seq_out); returns 0 on timeout, else total bytes.
// `buf` is the reassembly target (message bytes land at their offsets); `scratch` holds one recv() result.
static ssize_t recv_msg(int fd, char *buf, char *scratch, size_t cap, struct sockaddr_in *from, double deadline, uint32_t want_seq, uint32_t *seq_out) {
    static unsigned char seen[MAXSEG];
    uint32_t cur = want_seq, total = 0, nseg = 0, got = 0;
    for (;;) {
        ssize_t r = rx(fd, scratch, cap, from, deadline);
        if (r == 0) return 0;
        for (ssize_t pos = 0; pos + HDR <= r; pos += seg) {          // GRO: several segments per recv, each `seg` bytes
            uint32_t sseq, stotal, soff; memcpy(&sseq, scratch + pos, 4); memcpy(&stotal, scratch + pos + 4, 4); memcpy(&soff, scratch + pos + 8, 4);
            if (want_seq && sseq != want_seq) continue;                // stale segment of a lost round
            if (stotal < HDR || stotal > cap || soff >= stotal || soff % seg) continue;   // malformed
            if (sseq != cur || stotal != total) {                       // first segment, or (server) a newer round: restart
                cur = sseq; total = stotal; nseg = (total + seg - 1) / seg; got = 0;
                if (nseg > MAXSEG) { nseg = 0; continue; }
                memset(seen, 0, nseg);
            }
            uint32_t idx = soff / seg; size_t len = (size_t)(r - pos) < (size_t)seg ? (size_t)(r - pos) : (size_t)seg;
            size_t want = (idx + 1 == nseg) ? total - soff : (size_t)seg;
            if (len < want || seen[idx]) continue;                       // short or duplicated segment does not count
            memcpy(buf + soff, scratch + pos, want); seen[idx] = 1; got++;
            if (got == nseg) { if (seq_out) *seq_out = cur; return (ssize_t)total; }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: udpgso serve PORT | client HOST PORT SIZE N [opts]\n"); return 2; }
    int is_server = !strcmp(argv[1], "serve"), fixed = is_server ? 3 : 6;
    for (int i = fixed; i < argc; i++) {
        if (!strcmp(argv[i], "-S")) spin = 1;
        else if (!strcmp(argv[i], "-G")) gro = 0;
        else if (!strcmp(argv[i], "-C") && i + 1 < argc) cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-L") && i + 1 < argc) lat_us = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) seg = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) discard = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) timeout_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) sport = atoi(argv[++i]);
        else { fprintf(stderr, "unknown opt %s\n", argv[i]); return 2; }
    }
    if (seg < HDR + 1 || seg > 65000) { fprintf(stderr, "bad -m\n"); return 2; }
    char *buf = malloc(1 << 17), *scratch = malloc(1 << 17); memset(buf, 0x5a, 1 << 17);
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in from;
    if (is_server) {
        struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(atoi(argv[2])), .sin_addr.s_addr = INADDR_ANY };
        int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(fd, (struct sockaddr *)&a, sizeof a)) { perror("bind"); return 1; }
        tune(fd);
        for (;;) {
            uint32_t seq; ssize_t n = recv_msg(fd, buf, scratch, 1 << 16, &from, 0, 0, &seq);
            if (n > 0) send_msg(fd, buf, seq, n, &from);
        }
    }
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(atoi(argv[3])) };
    inet_aton(argv[2], &a.sin_addr);
    int size = atoi(argv[4]), n = atoi(argv[5]); if (size < HDR) size = HDR;
    if (size % seg && size % seg < HDR) {   // the last segment must carry its whole header
        int up = size + (HDR - size % seg); fprintf(stderr, "size %d rounded up to %d so the last segment holds a %d-byte header\n", size, up, HDR); size = up; }
    if ((size + seg - 1) / seg > MAXSEG || size > (1 << 16)) { fprintf(stderr, "too many segments\n"); return 2; }
    if (sport) { struct sockaddr_in b = { .sin_family = AF_INET, .sin_port = htons(sport) }; int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); if (bind(fd, (struct sockaddr *)&b, sizeof b)) { perror("bind sport"); return 1; } }
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { perror("connect"); return 1; }
    tune(fd);
    double *lat = malloc(sizeof(double) * n); int kept = 0, lost = 0;
    for (int i = 0; i < n; i++) {
        uint32_t seq = i + 1; double t0 = now_us();
        if (send_msg(fd, buf, seq, size, NULL)) return 1;
        ssize_t r = recv_msg(fd, buf, scratch, 1 << 16, &from, t0 + timeout_ms * 1000.0, seq, NULL);
        double t1 = now_us();
        if (r == 0) { lost++; continue; }
        if (r != size) { lost++; continue; }   // reply did not carry the full payload
        if (i >= discard) lat[kept++] = t1 - t0;
    }
    if (!kept) { printf("no samples (lost %d)\n", lost); return 1; }
    qsort(lat, kept, sizeof(double), cmpd);
    printf("size=%d seg=%d gro=%d n=%d lost=%d  min=%.1f p50=%.1f p90=%.1f p99=%.1f max=%.1f us\n",
           size, seg, gro, kept, lost, lat[0], lat[kept / 2], lat[kept * 9 / 10], lat[kept * 99 / 100], lat[kept - 1]);
    return 0;
}
