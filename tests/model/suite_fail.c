/*
 * A model's pass made to fail, for the family suite (family_suite.h's fail_pass) on a real
 * model: the linker wraps hipStreamCreate and hipStreamSynchronize for the model suites
 * (-Wl,--wrap=...), and the nth synchronization of the model's stream after fail_pass gives an
 * error, as a kernel that failed would. The model's stream is the first one hipStreamCreate
 * makes: the forward pass's (a drafter's own stream comes from hipStreamCreateWithFlags). A
 * plain step synchronizes that stream once, at its end.
 */
#include "suite_fail.h"

#include <hip/hip_runtime.h>
#include <stdint.h>

static hipStream_t model_stream;
static bool known;
static uint32_t countdown; /* synchronizations of the model's stream until one fails; 0: none */

// The linker's names, and it must see them.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming,misc-use-internal-linkage)
hipError_t __real_hipStreamCreate(hipStream_t *stream);
hipError_t __wrap_hipStreamCreate(hipStream_t *stream);
hipError_t __real_hipStreamSynchronize(hipStream_t stream);
hipError_t __wrap_hipStreamSynchronize(hipStream_t stream);

hipError_t __wrap_hipStreamCreate(hipStream_t *stream)
{
    const hipError_t e = __real_hipStreamCreate(stream);
    if (e == hipSuccess && !known) {
        model_stream = *stream;
        known = true;
    }
    return e;
}

hipError_t __wrap_hipStreamSynchronize(hipStream_t stream)
{
    const hipError_t e = __real_hipStreamSynchronize(stream);
    if (!known || stream != model_stream || countdown == 0) {
        return e;
    }
    countdown--;
    return countdown == 0 ? hipErrorLaunchFailure : e;
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming,misc-use-internal-linkage)

void suite_fail_pass(struct rf_engine *e, uint32_t nth)
{
    (void)e;
    countdown = nth;
}
