/* Host-side helpers of the MI300A path. */
#pragma once
#include <cstdlib>

static inline int sluEnvInt(const char *n, int def)
{
    const char *s = getenv(n);
    return (s && *s) ? atoi(s) : def;
}
