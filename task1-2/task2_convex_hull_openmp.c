#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define BASE_THRESHOLD 2048
#define TASK_THRESHOLD 16384

typedef struct {
    double x;
    double y;
} Point;

typedef struct {
    Point *points;
    long count;
} Hull;

long double orientation(Point a, Point b, Point c) {
    return ((long double)b.x - a.x) * ((long double)c.y - a.y) - ((long double)b.y - a.y) * ((long double)c.x - a.x);
}

int compare_points(const void *a, const void *b) {
    const Point *p1 = a;
    const Point *p2 = b;
    if (p1->x < p2->x) return -1;
    if (p1->x > p2->x) return 1;
    if (p1->y < p2->y) return -1;
    if (p1->y > p2->y) return 1;
    return 0;
}

Hull hull_from_sorted_points(Point *points, long count) {
    Point *work = malloc((size_t)(2 * count) * sizeof(Point));
    long k = 0;
    for (long i = 0; i < count; ++i) {
        while (k >= 2 && orientation(work[k - 2], work[k - 1], points[i]) <= 0) {
            --k;
        }
        work[k++] = points[i];
    }
    long lower_count = k;
    for (long i = count - 2; i >= 0; --i) {
        while (k > lower_count && orientation(work[k - 2], work[k - 1], points[i]) <= 0) {
            --k;
        }
        work[k++] = points[i];
    }
    if (k > 1) --k;
    Point *result = malloc((size_t)k * sizeof(Point));
    for (long i = 0; i < k; ++i) result[i] = work[i];
    free(work);
    Hull hull;
    hull.points = result;
    hull.count = k;
    return hull;
}

Hull merge_fallback(Hull left, Hull right) {
    long count = left.count + right.count;
    Point *candidates = malloc((size_t)count * sizeof(Point));
    for (long i = 0; i < left.count; ++i) candidates[i] = left.points[i];
    for (long i = 0; i < right.count; ++i) candidates[left.count + i] = right.points[i];
    free(left.points);
    free(right.points);
    qsort(candidates, (size_t)count, sizeof(Point), compare_points);
    Hull hull = hull_from_sorted_points(candidates, count);
    free(candidates);
    return hull;
}

long rightmost_bottom(Point *points, long count) {
    long best = 0;
    for (long i = 1; i < count; ++i) {
        if (points[i].x > points[best].x ||
            (points[i].x == points[best].x && points[i].y < points[best].y)) {
            best = i;
        }
    }
    return best;
}

long leftmost_bottom(Point *points, long count) {
    long best = 0;
    for (long i = 1; i < count; ++i) {
        if (points[i].x < points[best].x ||
            (points[i].x == points[best].x && points[i].y < points[best].y)) {
            best = i;
        }
    }
    return best;
}

long rightmost_top(Point *points, long count) {
    long best = 0;
    for (long i = 1; i < count; ++i) {
        if (points[i].x > points[best].x ||
            (points[i].x == points[best].x && points[i].y > points[best].y)) {
            best = i;
        }
    }
    return best;
}

long leftmost_top(Point *points, long count) {
    long best = 0;
    for (long i = 1; i < count; ++i) {
        if (points[i].x < points[best].x ||
            (points[i].x == points[best].x && points[i].y > points[best].y)) {
            best = i;
        }
    }
    return best;
}

Hull merge_hulls(Hull left, Hull right) {
    long left_max_x = 0;
    long right_min_x = 0;
    for (long i = 1; i < left.count; ++i) {
        if (left.points[i].x > left.points[left_max_x].x) left_max_x = i;
    }
    for (long i = 1; i < right.count; ++i) {
        if (right.points[i].x < right.points[right_min_x].x) right_min_x = i;
    }
    if (left.count < 3 || right.count < 3 ||
        left.points[left_max_x].x == right.points[right_min_x].x) {
        return merge_fallback(left, right);
    }
    long max_moves = left.count + right.count;
    long moves = 0;
    long i_upper = rightmost_bottom(left.points, left.count);
    long j_upper = leftmost_bottom(right.points, right.count);
    int changed;
    do {
        changed = 0;
        while (moves <= max_moves &&
               orientation(left.points[i_upper], right.points[j_upper], left.points[(i_upper + 1) % left.count]) >= 0) {
            i_upper = (i_upper + 1) % left.count;
            changed = 1;
            ++moves;
        }
        while (moves <= max_moves &&
               orientation(left.points[i_upper], right.points[j_upper], right.points[(j_upper + right.count - 1) % right.count]) >= 0) {
            j_upper = (j_upper + right.count - 1) % right.count;
            changed = 1;
            ++moves;
        }
    } while (changed && moves <= max_moves);
    if (moves > max_moves) return merge_fallback(left, right);
    long i_lower = rightmost_top(left.points, left.count);
    long j_lower = leftmost_top(right.points, right.count);
    moves = 0;
    do {
        changed = 0;
        while (moves <= max_moves &&
               orientation(left.points[i_lower], right.points[j_lower], left.points[(i_lower + left.count - 1) % left.count]) <= 0) {
            i_lower = (i_lower + left.count - 1) % left.count;
            changed = 1;
            ++moves;
        }
        while (moves <= max_moves &&
               orientation(left.points[i_lower], right.points[j_lower], right.points[(j_lower + 1) % right.count]) <= 0) {
            j_lower = (j_lower + 1) % right.count;
            changed = 1;
            ++moves;
        }
    } while (changed && moves <= max_moves);
    if (moves > max_moves) return merge_fallback(left, right);
    Hull hull;
    hull.points = malloc((size_t)(left.count + right.count) * sizeof(Point));
    hull.count = 0;
    long j = j_lower;
    while (1) {
        hull.points[hull.count++] = right.points[j];
        if (j == j_upper) break;
        j = (j + 1) % right.count;
    }
    long i = i_upper;
    while (1) {
        hull.points[hull.count++] = left.points[i];
        if (i == i_lower) break;
        i = (i + 1) % left.count;
    }
    free(left.points);
    free(right.points);
    return hull;
}

Hull build_hull(Point *points, long begin, long end) {
    long count = end - begin;
    if (count <= BASE_THRESHOLD) {
        return hull_from_sorted_points(points + begin, count);
    }
    long middle = begin + count / 2;
    Hull left;
    Hull right;
    if (count >= TASK_THRESHOLD) {
        #pragma omp task shared(left) firstprivate(points, begin, middle)
        {
            left = build_hull(points, begin, middle);
        }
        #pragma omp task shared(right) firstprivate(points, middle, end)
        {
            right = build_hull(points, middle, end);
        }
        #pragma omp taskwait
    } else {
        left = build_hull(points, begin, middle);
        right = build_hull(points, middle, end);
    }

    return merge_hulls(left, right);
}

int main(void) {
    long count;
    if (scanf("%ld", &count) != 1 || count <= 0 || count > 100000000) {
        fprintf(stderr, "Invalid number of points\n");
        return 1;
    }
    Point *points = malloc((size_t)count * sizeof(Point));
    for (long i = 0; i < count; ++i) {
        if (scanf("%lf %lf", &points[i].x, &points[i].y) != 2) {
            fprintf(stderr, "Invalid point data\n");
            return 1;
        }
    }
    double start = omp_get_wtime();
    qsort(points, (size_t)count, sizeof(Point), compare_points);
    Hull hull;
    int threads_used = 1;
    #pragma omp parallel shared(hull, threads_used, points, count)
    {
        #pragma omp single
        {
            threads_used = omp_get_num_threads();
            hull = build_hull(points, 0, count);
        }
    }
    double seconds = omp_get_wtime() - start;
    printf("%ld\n", hull.count);
    for (long i = 0; i < hull.count; ++i) {
        printf("%.17g %.17g\n", hull.points[i].x, hull.points[i].y);
    }
    fprintf(stderr, "threads=%d compute_seconds=%.9f\n", threads_used, seconds);
    free(hull.points);
    free(points);
    return 0;
}
