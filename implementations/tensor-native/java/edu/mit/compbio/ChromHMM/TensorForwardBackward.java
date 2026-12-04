package edu.mit.compbio.ChromHMM;

/**
 * The kernel that tensor-java's ChromHMM.java calls (same class name and API), with the work done by the native
 * library libtensorfb when one is loaded (java -Dtensorfb.library=<path>, see TensorNative), and by the pure-Java
 * kernel of tensor-java otherwise.
 *
 * The parent class, TensorForwardBackwardJava, is tensor-java's TensorForwardBackward.java renamed by the Makefile
 * (build/java/). Runs, Work and makeRuns are inherited from it; only estep is replaced.
 */
class TensorForwardBackward extends TensorForwardBackwardJava
{
    static double estep(int[] obs, Runs runs, double[][] emissionproducts, double[] probinit, double[][] transitionprobs,
                        double[][] gammaObservedSum, double[][] sxi, double[] gamma0, double[][] gamma, Work work)
    {
        double[] dloglike = new double[1];
        if (TensorNative.estep(obs, runs, emissionproducts, probinit, transitionprobs, gammaObservedSum, sxi, gamma0,
                               gamma, dloglike))
        {
            return dloglike[0];
        }
        return TensorForwardBackwardJava.estep(obs, runs, emissionproducts, probinit, transitionprobs,
                                               gammaObservedSum, sxi, gamma0, gamma, work);
    }
}
