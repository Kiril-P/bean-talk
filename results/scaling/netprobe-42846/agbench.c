#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
/* Time MPI_Allgatherv of n bytes in total per call (split evenly), and a tiny allgather. */
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int r, p; MPI_Comm_rank(MPI_COMM_WORLD, &r); MPI_Comm_size(MPI_COMM_WORLD, &p);
    char host[256]; int len; MPI_Get_processor_name(host, &len);
    printf("rank %d on %s\n", r, host); fflush(stdout);
    int sizes[] = {8, 28 * 1000, 28 * 12538};
    for (int s = 0; s < 3; ++s) {
        int total = sizes[s] < p ? p : sizes[s];
        int each = total / p;
        int* counts = malloc(p * sizeof(int)); int* displs = malloc(p * sizeof(int));
        for (int i = 0; i < p; ++i) { counts[i] = each; displs[i] = i * each; }
        char* send = calloc(each, 1); char* recv = calloc((size_t)each * p, 1);
        int reps = 200;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int k = 0; k < reps; ++k) {
            int c = each; MPI_Allgather(&c, 1, MPI_INT, counts, 1, MPI_INT, MPI_COMM_WORLD);
            MPI_Allgatherv(send, each, MPI_BYTE, recv, counts, displs, MPI_BYTE, MPI_COMM_WORLD);
        }
        double t = (MPI_Wtime() - t0) / reps;
        if (r == 0) printf("bytes %d: %.3f ms per (Allgather + Allgatherv)\n", each * p, t * 1e3);
        free(counts); free(displs); free(send); free(recv);
    }
    MPI_Finalize();
    return 0;
}
