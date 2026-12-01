// timer.h - wall-clock timer
#ifndef KNN_TIMER_H
#define KNN_TIMER_H

#include <time.h>

static inline double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#endif