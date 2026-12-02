#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

uint64_t next_random(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717); // xorshift64*
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s attempts [threads]\n", argv[0]);
        return 1;
    }

    char *end;
    errno = 0;
    unsigned long long attempts = strtoull(argv[1], &end, 10);
    if (errno == ERANGE || end == argv[1] || *end != '\0' ||
        argv[1][0] == '-' || attempts == 0) {
        fprintf(stderr, "attempts must be a positive integer\n");
        return 1;
    }

    if (argc == 3) {
        errno = 0;
        long threads = strtol(argv[2], &end, 10);
        if (errno == ERANGE || end == argv[2] || *end != '\0' ||
            threads <= 0 || threads > INT_MAX) {
            fprintf(stderr, "threads must be a positive integer\n");
            return 1;
        }
        omp_set_num_threads((int) threads);
    }

    omp_set_dynamic(0);

    unsigned long long inside = 0;
    int actual_threads = 0;
    double start = omp_get_wtime();

    #pragma omp parallel reduction(+:inside)
    {
        int thread_id = omp_get_thread_num();
        uint64_t state = UINT64_C(4) ^
                         ((uint64_t) (thread_id + 1) * UINT64_C(0x9E3779B97F4A7C15));
        if (state == 0) state = 1;

        #pragma omp single
        actual_threads = omp_get_num_threads();

        #pragma omp for schedule(static)
        for (unsigned long long i = 0; i < attempts; ++i) {
            double x = 2.0 * (double) (next_random(&state) >> 11) /
                       9007199254740992.0 - 1.0; // 2^53
            double y = 2.0 * (double) (next_random(&state) >> 11) /
                       9007199254740992.0 - 1.0;

            if (x * x + y * y <= 1.0) inside++;
        }
    }

    double elapsed = omp_get_wtime() - start;
    double pi = 4.0 * (double) inside / (double) attempts;

    // CSV columns: attempts, threads, points_inside, pi, time_seconds
    printf("%llu,%d,%llu,%.12f,%.9f\n",
           attempts, actual_threads, inside, pi, elapsed);

    return 0;
}
