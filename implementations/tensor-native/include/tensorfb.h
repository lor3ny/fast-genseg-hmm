/*
 * libtensorfb: the tensor forward-backward of ChromHMM (one chromosome per call) as a native library.
 *
 * One interface, several backends, each built into its own library by the Makefile:
 *   src/cpu/tensorfb.cpp   C++             -> build/libtensorfb_cpu.so
 *   src/cuda/tensorfb.cu   CUDA            -> build/libtensorfb_cuda.so
 * The Java ChromHMM loads one of them (java -Dtensorfb.library=<path>) and calls tfb_estep in place of its own
 * kernel, TensorForwardBackward.estep of implementations/tensor-java. Without a library, or when tfb_estep returns
 * TFB_NOT_IMPLEMENTED, the Java kernel runs instead, so the jar works everywhere.
 *
 * The algorithm to implement is that of implementations/tensor-java/edu/mit/compbio/ChromHMM/TensorForwardBackward.java
 * (Brick construction, forward pass over the runs, backward pass with posteriors and expected transitions); the
 * results must match it up to rounding.
 *
 * Arrays are flat, row-major, and belong to the caller (the Java heap arrays themselves: do not keep pointers
 * after the call returns). Inputs are const. gammaobservedsum and sxi are running totals over the chromosomes: the
 * kernel adds to them, bin by bin as the Java kernel does, so that the sums are taken in the same order. The other
 * outputs are overwritten. An output pointer may be NULL when the caller does not need it.
 */
#ifndef TENSORFB_H
#define TENSORFB_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TFB_API __attribute__((visibility("default")))

/* Return codes of tfb_estep. */
#define TFB_OK 0              /* done: the outputs are written */
#define TFB_NOT_IMPLEMENTED 1 /* this backend has no kernel yet: the caller uses its own */
#define TFB_ERROR 2           /* failure (e.g. a CUDA error): the caller stops */

/* The name of the backend ("cpu", "cuda"), printed by the Java side when it loads the library. */
TFB_API const char *tfb_backend(void);

/*
 * Forward-backward on one chromosome of numtime bins.
 *
 *   obs[numtime]                     observation combination of each bin, 0..numcombo-1
 *   runcombo, runfirst, runlength    [numruns] the runs of bins 1..T-1 (TensorForwardBackward.makeRuns):
 *                                    combination, first bin and length (at most 256 bins) of each run
 *   emissionproducts[numcombo * numstates]   P(combination | state)
 *   probinit[numstates]                      initial probabilities
 *   transitionprobs[numstates * numstates]   transitionprobs[i * numstates + j] = P(j | i)
 *
 *   gammaobservedsum[numcombo * numstates]   in/out: adds the posteriors of the bins showing each combination
 *   sxi[numstates * numstates]               in/out: adds the expected transitions i -> j
 *   gamma0[numstates]                        out: posteriors of bin 0
 *   gamma[numtime * numstates]               out: posteriors of every bin (MakeSegmentation only)
 *   loglike[1]                               out: log-likelihood of the chromosome
 *
 * Returns TFB_OK, TFB_NOT_IMPLEMENTED or TFB_ERROR.
 */
TFB_API int tfb_estep(int32_t numtime, const int32_t *obs,
                      int32_t numruns, const int32_t *runcombo, const int32_t *runfirst, const int32_t *runlength,
                      int32_t numstates, int32_t numcombo,
                      const double *emissionproducts, const double *probinit, const double *transitionprobs,
                      double *gammaobservedsum, double *sxi, double *gamma0, double *gamma, double *loglike);

#ifdef __cplusplus
}
#endif

#endif
