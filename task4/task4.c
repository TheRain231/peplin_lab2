#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double F(double z) {
    return 0.5 * erfc(-z / sqrt(2.0));
}

double normal_quantile(double u) {
    double left = -10, right = 10;
    for (int i = 0; i < 54; i++) {
        double middle = (left + right) / 2;
        if (F(middle) < u) left = middle;
        else right = middle;
    }
    return (left + right) / 2;
}

double sobol(uint64_t index) {
    double value = 0, weight = 0.5;
    while (index != 0) {
        int remainder = index % 4;
        if (remainder == 1 || remainder == 2) value += weight;
        index /= 2;
        weight /= 2;
    }
    return value;
}

int main(int argc, char **argv) {
    (void)argc;
    long long N = atoll(argv[1]);
    int threads = atoi(argv[2]);
    int use_sobol = strcmp(argv[3], "sobol") == 0;
    double S0 = atof(argv[5]), K = atof(argv[6]), r = atof(argv[7]);
    double sigma = atof(argv[8]), T = atof(argv[9]);

    double C_BS = fmax(S0 - K * exp(-r * T), 0);
    if (sigma > 0 && T > 0) {
        double d1 = (log(S0 / K) + (r + sigma * sigma / 2) * T) / (sigma * sqrt(T));
        double d2 = d1 - sigma * sqrt(T);
        C_BS = S0 * F(d1) - K * exp(-r * T) * F(d2);
    }

    double *u = malloc((size_t)N * sizeof(double));
    omp_set_dynamic(0);
    double start = omp_get_wtime();

    
    uint64_t x = 1;
    const uint64_t a = 302875106592253; //13^13
    const uint64_t m = 576460752303423488;  //2^59
    for (long long i = 0; i < N; i++) {
        if (use_sobol) {
            u[i] = sobol((uint64_t)i + 1);
        } else {
            x = (a * x) % m;
            u[i] = ((double)(x / 128) + 0.5) / 4503599627370496.0;
        }
    }

    double sum = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
    for (long long i = 0; i < N; i++) {
        double z = normal_quantile(u[i]);
        double ST = S0 * exp((r - sigma * sigma / 2) * T + sigma * sqrt(T) * z);
        sum += fmax(ST - K, 0);
    }
    double C_MC = exp(-r * T) * (sum / N);
    double seconds = omp_get_wtime() - start;

    puts("generator,option,n,threads,price,analytic,abs_error,seconds");
    printf("%s,call,%lld,%d,%.12g,%.12g,%.12g,%.9f\n",
           argv[3], N, threads, C_MC, C_BS, fabs(C_MC - C_BS), seconds);
    free(u);
    return 0;
}
