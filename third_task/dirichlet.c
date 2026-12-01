#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define EDGE_TEMPERATURE 20.0
#define SOURCE_SCALE 160.0

static double update_block(double *u, const double *shape, int n, double h2,
                           int first_row, int last_row, int first_col, int last_col) {
    double max_delta = 0.0;
    for (int i = first_row; i < last_row; ++i) {
        size_t row = (size_t)i * n;
        for (int j = first_col; j < last_col; ++j) {
            size_t k = row + j;
            double f = -2.0 * SOURCE_SCALE * (shape[i] + shape[j]);
            double next = 0.25 * (u[k - n] + u[k + n] + u[k - 1] + u[k + 1] - h2 * f);
            double delta = fabs(next - u[k]);
            u[k] = next;
            if (delta > max_delta) max_delta = delta;
        }
    }
    return max_delta;
}

static int read_integer(const char *text, int minimum) {
    char *end;
    long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < minimum || value > INT_MAX) return 0;
    return (int)value;
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "Usage: %s n threads block_size eps [output.csv]\n", argv[0]);
        return 1;
    }

    int n = read_integer(argv[1], 3);
    int threads = read_integer(argv[2], 1);
    int block_size = read_integer(argv[3], 1);
    char *end;
    double eps = strtod(argv[4], &end);
    if (!n || !threads || !block_size || end == argv[4] || *end != '\0' ||
        !isfinite(eps) || eps <= 0.0) {
        fprintf(stderr, "Expected n >= 3, threads >= 1, block_size >= 1 and eps > 0\n");
        return 1;
    }

    double h = 1.0 / (n - 1);
    double h2 = h * h;
    size_t point_count = (size_t)n * n;
    double *u = malloc(point_count * sizeof(*u));
    double *shape = malloc((size_t)n * sizeof(*shape));
    for (size_t k = 0; k < point_count; ++k) u[k] = EDGE_TEMPERATURE;
    for (int i = 0; i < n; ++i) {
        double x = i * h;
        shape[i] = x * (1.0 - x);
    }

    int blocks = (n - 3) / block_size + 1;
    int actual_threads = 1;
    int iterations = 0;
    double last_delta = 0.0;
    omp_set_dynamic(0);
    double start = omp_get_wtime();
    if (threads == 1) {
        do {
            last_delta = update_block(u, shape, n, h2, 1, n - 1, 1, n - 1);
            ++iterations;
        } while (last_delta > eps);
    } else {
        double max_delta = 0.0;
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp single
            actual_threads = omp_get_num_threads();

            do {
                for (int diagonal = 0; diagonal <= 2 * (blocks - 1); ++diagonal) {
                    int first = diagonal < blocks ? 0 : diagonal - blocks + 1;
                    int last = diagonal < blocks ? diagonal : blocks - 1;
                    // The implicit barrier prepares the next block diagonal.
                    #pragma omp for schedule(static) reduction(max:max_delta)
                    for (int i = first; i <= last; ++i) {
                        int j = diagonal - i;
                        int row = 1 + i * block_size;
                        int col = 1 + j * block_size;
                        int row_end = n - 1;
                        int col_end = n - 1;
                        if (block_size < row_end - row) row_end = row + block_size;
                        if (block_size < col_end - col) col_end = col + block_size;
                        double delta = update_block(u, shape, n, h2, row, row_end, col, col_end);
                        if (delta > max_delta) max_delta = delta;
                    }
                }
                #pragma omp single
                {
                    last_delta = max_delta;
                    max_delta = 0.0;
                    ++iterations;
                }
            } while (last_delta > eps);
        }
    }
    double seconds = omp_get_wtime() - start;

    double max_error = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double exact = EDGE_TEMPERATURE + SOURCE_SCALE * shape[i] * shape[j];
            double error = fabs(u[(size_t)i * n + j] - exact);
            if (error > max_error) max_error = error;
        }
    }

    if (argc == 6) {
        FILE *output = fopen(argv[5], "w");
        if (!output) {
            perror(argv[5]);
            return 1;
        }
        fprintf(output, "x,y,temperature\n");
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                fprintf(output, "%.17g,%.17g,%.17g\n", j * h, i * h, u[(size_t)i * n + j]);
        if (fclose(output) != 0) {
            perror(argv[5]);
            return 1;
        }
    }

    free(shape);
    free(u);
    printf("threads=%d\niterations=%d\nseconds=%.9f\nmax_delta=%.12g\nmax_error=%.12g\n",
           actual_threads, iterations, seconds, last_delta, max_error);
    return 0;
}
