// udppp: UDP ping-pong latency, one request in flight, request and reply of equal size.
// A message larger than one datagram is split into chunks of -m bytes (default 1472 = 1500 MTU minus IP/UDP),
// each chunk tagged {seq, idx, nchunks}. The server replies with the same number of chunks once it has all of
// them for the current seq; the client times from the first chunk sent to the last reply chunk received.
//
//   udppp serve PORT [opts]
//   udppp client HOST PORT SIZE N [opts]       prints min/p50/p90/p99/max in microseconds (first -d rounds dropped)
//
// opts (both sides):
//   -S      spin: non-blocking recv loop instead of sleeping in recv
//   -B US   SO_BUSY_POLL US (+ SO_PREFER_BUSY_POLL); needs a driver with NAPI ids to do anything
//   -C CPU  pin to CPU
//   -L US   hold /dev/cpu_dma_latency at US (root)
//   -m B    chunk (datagram payload) size, default 1472
//   -d N    client: discard the first N rounds (default 200)
//   -t MS   client: per-round timeout in ms (default 200); a timed-out round is counted as lost and skipped
//   -p PORT client: bind this source port (makes the bond's layer3+4 slave hash deterministic)
//   -H      client: also print a 10 us histogram of the kept samples
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifndef SO_PREFER_BUSY_POLL
#define SO_PREFER_BUSY_POLL 69
#endif

struct hdr { uint32_t seq, idx, n; };

static int spin, busy_us = -1, cpu = -1, lat_us = -1, chunk = 1472, discard = 200, timeout_ms = 200, sport = 0, histo = 0;

static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }

static void tune(int fd) {
    int one = 1;
    if (cpu >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); if (sched_setaffinity(0, sizeof s, &s)) perror("affinity"); }
    if (lat_us >= 0) {
        int lf = open("/dev/cpu_dma_latency", O_WRONLY); int32_t v = lat_us;
        if (lf < 0 || write(lf, &v, sizeof v) != sizeof v) perror("cpu_dma_latency");
    }
    if (busy_us >= 0) {
        if (setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof busy_us)) perror("SO_BUSY_POLL");
        if (setsockopt(fd, SOL_SOCKET, SO_PREFER_BUSY_POLL, &one, sizeof one)) perror("SO_PREFER_BUSY_POLL");
    }
    int sz = 4 << 20;
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz);
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
    if (spin) fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
}

// receive one datagram; returns len, 0 on timeout (deadline_us > 0), -1 on error. Spinning sockets are
// non-blocking and loop; blocking sockets wait in poll() for what is left of the deadline, so a lost chunk is
// counted as a lost round instead of hanging the run.
static ssize_t rx(int fd, void *buf, size_t cap, struct sockaddr_in *from, double deadline_us) {
    socklen_t fl;
    for (;;) {
        if (!spin && deadline_us > 0) {
            double left = deadline_us - now_us();
            if (left <= 0) return 0;
            struct pollfd pfd = { fd, POLLIN, 0 };
            int pr = poll(&pfd, 1, (int)(left / 1000.0) + 1);
            if (pr == 0) return 0;
            if (pr < 0 && errno != EINTR) return -1;
            if (pr < 0) continue;
        }
        fl = sizeof *from;
        ssize_t r = recvfrom(fd, buf, cap, 0, (struct sockaddr *)from, &fl);
        if (r >= 0) return r;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return -1;
        if (deadline_us > 0 && now_us() > deadline_us) return 0;
    }
}

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: udppp serve PORT | client HOST PORT SIZE N [opts]\n"); return 2; }
    int is_server = !strcmp(argv[1], "serve");
    int fixed = is_server ? 3 : 6;
    if (argc < fixed) { fprintf(stderr, "bad args\n"); return 2; }
    for (int i = fixed; i < argc; i++) {
        if (!strcmp(argv[i], "-S")) spin = 1;
        else if (!strcmp(argv[i], "-B") && i + 1 < argc) busy_us = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-C") && i + 1 < argc) cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-L") && i + 1 < argc) lat_us = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) discard = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) timeout_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) sport = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-H")) histo = 1;
        else { fprintf(stderr, "unknown opt %s\n", argv[i]); return 2; }
    }
    if (chunk < (int)sizeof(struct hdr) + 1 || chunk > 65000) { fprintf(stderr, "bad chunk\n"); return 2; }
    // (the client checks nchunks <= 4096 below)
    int payload = chunk - sizeof(struct hdr);
    char *buf = malloc(65536);
    memset(buf, 0x5a, 65536);

    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) { perror("socket"); return 1; }

    if (is_server) {
        struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(atoi(argv[2])), .sin_addr.s_addr = INADDR_ANY };
        int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(fd, (struct sockaddr *)&a, sizeof a)) { perror("bind"); return 1; }
        tune(fd);
        struct sockaddr_in from;
        uint32_t cur = ~0u, got = 0;
        static size_t lens[4096]; // each chunk's length as received, so the reply mirrors the request byte for byte
        static unsigned char seen[4096];
        for (;;) {
            ssize_t r = rx(fd, buf, 65536, &from, 0);
            if (r < (ssize_t)sizeof(struct hdr)) continue;
            struct hdr h; memcpy(&h, buf, sizeof h);
            if (h.n == 0 || h.n > 4096 || h.idx >= h.n) continue;
            if (h.seq != cur) { cur = h.seq; got = 0; memset(seen, 0, h.n); }
            if (seen[h.idx]) continue;      // a duplicated datagram does not stand in for a missing index
            seen[h.idx] = 1; lens[h.idx] = (size_t)r;
            got++;
            if (got < h.n) continue;
            // all chunks for this seq: reply with n chunks, each the length of the request chunk with the same index
            for (uint32_t k = 0; k < h.n; k++) {
                struct hdr rh = { h.seq, k, h.n }; memcpy(buf, &rh, sizeof rh);
                if (sendto(fd, buf, lens[k], 0, (struct sockaddr *)&from, sizeof from) < 0 && errno != EAGAIN) perror("sendto");
            }
            got = 0;
        }
    }

    // client
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(atoi(argv[3])) };
    if (!inet_aton(argv[2], &a.sin_addr)) { fprintf(stderr, "bad host\n"); return 2; }
    int size = atoi(argv[4]), n = atoi(argv[5]);
    if (sport) { struct sockaddr_in b = { .sin_family = AF_INET, .sin_port = htons(sport), .sin_addr.s_addr = INADDR_ANY };
        int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); if (bind(fd, (struct sockaddr *)&b, sizeof b)) { perror("bind sport"); return 1; } }
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { perror("connect"); return 1; }
    tune(fd);
    uint32_t nchunks = (size + payload - 1) / payload; if (nchunks == 0) nchunks = 1;
    if (nchunks > 4096) { fprintf(stderr, "too many chunks\n"); return 2; }
    int last = size - (nchunks - 1) * payload; if (last <= 0) last = 1;
    double *lat = malloc(sizeof(double) * n);
    int kept = 0, lost = 0, short_replies = 0;
    struct sockaddr_in from;
    for (int i = 0; i < n; i++) {
        uint32_t seq = i + 1;
        double t0 = now_us();
        for (uint32_t k = 0; k < nchunks; k++) {
            struct hdr h = { seq, k, nchunks }; memcpy(buf, &h, sizeof h);
            size_t len = sizeof h + (k + 1 == nchunks ? last : payload);
            while (send(fd, buf, len, 0) < 0) { if (errno != EAGAIN && errno != EINTR) { perror("send"); return 1; } }
        }
        double deadline = t0 + timeout_ms * 1000.0;
        uint32_t got = 0; int timed_out = 0; size_t bytes = 0;
        unsigned char rseen[4096]; memset(rseen, 0, nchunks);
        while (got < nchunks) {
            ssize_t r = rx(fd, buf, 65536, &from, deadline);
            if (r == 0) { timed_out = 1; break; }
            if (r < (ssize_t)sizeof(struct hdr)) continue;
            struct hdr h; memcpy(&h, buf, sizeof h);
            if (h.seq != seq || h.n != nchunks || h.idx >= nchunks) continue;  // stale or malformed reply
            if (rseen[h.idx]) continue;  // a duplicate does not complete the exchange
            rseen[h.idx] = 1; got++; bytes += (size_t)r - sizeof h;
        }
        double t1 = now_us();
        if (timed_out) { lost++; continue; }
        if (bytes != (size_t)size) { lost++; short_replies++; continue; } // a reply that did not carry the full payload is not a round trip
        if (i >= discard) lat[kept++] = t1 - t0;
    }
    if (!kept) { printf("no samples (lost %d)\n", lost); return 1; }
    qsort(lat, kept, sizeof(double), cmpd);
    double sum = 0; for (int i = 0; i < kept; i++) sum += lat[i];
    printf("size=%d chunks=%u n=%d lost=%d (short replies %d)  min=%.1f p50=%.1f p90=%.1f p99=%.1f max=%.1f mean=%.1f us\n",
           size, nchunks, kept, lost, short_replies, lat[0], lat[kept / 2], lat[kept * 9 / 10], lat[kept * 99 / 100], lat[kept - 1], sum / kept);
    if (histo) {
        int b[64] = {0};
        for (int i = 0; i < kept; i++) { int k = (int)(lat[i] / 10); if (k > 63) k = 63; b[k]++; }
        for (int k = 0; k < 64; k++) if (b[k]) printf("  %3d-%3d us: %5d %s\n", k * 10, k * 10 + 9, b[k], k == 63 ? "(and above)" : "");
    }
    return 0;
}
