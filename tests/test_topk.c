/* Unit test: topk heap must match "sort everything, take first k". */
#include <stdio.h>
#include <stdlib.h>

#include "common/topk.h"

static int cmp_pair(const void *x, const void *y) {
    knn_pair_t a = *(const knn_pair_t *)x, b = *(const knn_pair_t *)y;
    return pair_greater(a, b) - pair_greater(b, a);
}

int main(void) {
    srand(596);
    int failures = 0;
    const int ks[] = {1, 5, 10, 100};
    for (int t = 0; t < 4; t++) {
        int k = ks[t], n = 10000;
        knn_pair_t *all = malloc(n * sizeof *all);
        knn_pair_t *storage = malloc(k * sizeof *storage);
        topk_t h;
        topk_init(&h, storage, k);
        for (int i = 0; i < n; i++) {
            /* rand() % 1000 creates many exact ties, testing the tie rule */
            all[i].dist = (float)(rand() % 1000);
            all[i].id = i;
            if (all[i].dist <= topk_threshold(&h)) topk_push(&h, all[i].dist, i);
        }
        topk_sort(&h);
        qsort(all, n, sizeof *all, cmp_pair);
        for (int j = 0; j < k; j++) {
            if (h.a[j].id != all[j].id) {
                printf("k=%d: mismatch at rank %d (heap id %d, expected %d)\n", k, j, h.a[j].id, all[j].id);
                failures++;
                break;
            }
        }
        free(all);
        free(storage);
    }
    printf(failures ? "test_topk FAILED\n" : "test_topk passed\n");
    return failures != 0;
}
