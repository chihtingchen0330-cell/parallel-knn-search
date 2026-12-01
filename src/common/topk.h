// topk.h - max-heap that keeps the k smallest distances
#ifndef KNN_TOPK_H
#define KNN_TOPK_H

#include <float.h>
#include <stdint.h>

typedef struct
{
    float dist;
    int32_t id;
} knn_pair_t;

typedef struct
{
    knn_pair_t *a; // heap storage (size k)
    int k;         // capacity
    int size;      // current count
} topk_t;

static inline void topk_init(topk_t *h, knn_pair_t *storage, int k)
{
    h->a = storage;
    h->k = k;
    h->size = 0;
}

// current k-th smallest distance (inf if not full yet)
static inline float topk_threshold(const topk_t *h)
{
    return h->size < h->k ? FLT_MAX : h->a[0].dist;
}

// compare by distance, break ties by id
static inline int pair_greater(knn_pair_t x, knn_pair_t y)
{
    return x.dist > y.dist || (x.dist == y.dist && x.id > y.id);
}

static inline void topk_sift_down(knn_pair_t *a, int n, int i)
{
    for (;;)
    {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && pair_greater(a[l], a[m]))
            m = l;
        if (r < n && pair_greater(a[r], a[m]))
            m = r;
        if (m == i)
            return;
        knn_pair_t t = a[i];
        a[i] = a[m];
        a[m] = t;
        i = m;
    }
}

static inline void topk_push(topk_t *h, float dist, int32_t id)
{
    knn_pair_t p = {dist, id};
    if (h->size < h->k)
    {
        // not full: append and sift up
        int i = h->size++;
        h->a[i] = p;
        while (i > 0)
        {
            int parent = (i - 1) / 2;
            if (!pair_greater(h->a[i], h->a[parent]))
                break;
            knn_pair_t t = h->a[i];
            h->a[i] = h->a[parent];
            h->a[parent] = t;
            i = parent;
        }
    }
    else if (pair_greater(h->a[0], p))
    {
        // full: replace root if new one is smaller
        h->a[0] = p;
        topk_sift_down(h->a, h->size, 0);
    }
}

// sort ascending by distance (destroys heap)
static inline void topk_sort(topk_t *h)
{
    for (int n = h->size - 1; n > 0; n--)
    {
        knn_pair_t t = h->a[0];
        h->a[0] = h->a[n];
        h->a[n] = t;
        topk_sift_down(h->a, n, 0);
    }
}

#endif