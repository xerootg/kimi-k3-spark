#include <cuda.h>
#include <cstdio>
int main(){ cuInit(0); CUdevice d; cuDeviceGet(&d,0); CUmemAllocationProp p={}; p.type=CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type=CU_MEM_LOCATION_TYPE_DEVICE; p.location.id=0;
 size_t mn=0,rc=0; cuMemGetAllocationGranularity(&mn,&p,CU_MEM_ALLOC_GRANULARITY_MINIMUM); cuMemGetAllocationGranularity(&rc,&p,CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
 printf("device granularity min %zu MiB recommended %zu MiB\n", mn>>20, rc>>20);
 int v=0; cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, d); printf("vmm %d\n", v);
 cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, d); printf("pageable access %d\n", v);
 cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, d); printf("uses host page tables %d\n", v);
 cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, d); printf("host native atomics %d\n", v);
 return 0; }
