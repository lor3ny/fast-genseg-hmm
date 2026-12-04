package edu.mit.compbio.ChromHMM;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

/**
 * Calls tfb_estep of the native library libtensorfb (include/tensorfb.h) through the Foreign Function & Memory API
 * (Java 22+). The library is the one named by the system property tensorfb.library, e.g.
 *   java --enable-native-access=ALL-UNNAMED -Dtensorfb.library=implementations/tensor-native/build/libtensorfb_cpu.so -jar ...
 * Without the property, or when the library has no kernel yet (TFB_NOT_IMPLEMENTED), estep returns false and the
 * caller runs the Java kernel. A message on stderr says which one runs.
 *
 * The int[] and double[] arrays are passed as they are, without copies (Linker.Option.critical with heap access);
 * only the double[][] arrays are flattened into per-thread buffers and copied back. The running totals
 * gammaObservedSum and sxi go in with their current values and the kernel adds to them, as the Java kernel does.
 */
final class TensorNative
{
    private static final int TFB_OK = 0;
    private static final int TFB_NOT_IMPLEMENTED = 1;

    private static final MethodHandle ESTEP = load();
    private static volatile boolean benabled = (ESTEP != null);

    /** Flat buffers of one thread, grown when needed. */
    private static final class Buffers
    {
        double[] emissionproducts = new double[0];
        double[] transitionprobs = new double[0];
        double[] gammaobservedsum = new double[0];
        double[] sxi = new double[0];
        double[] gamma = new double[0];
    }

    private static final ThreadLocal<Buffers> BUFFERS = ThreadLocal.withInitial(Buffers::new);

    private TensorNative()
    {
    }

    private static MethodHandle load()
    {
        String szlibrary = System.getProperty("tensorfb.library");
        if ((szlibrary == null) || szlibrary.isEmpty())
        {
            System.err.println("tensorfb: no native library (-Dtensorfb.library), using the Java kernel");
            return null;
        }
        Linker linker = Linker.nativeLinker();
        SymbolLookup lookup = SymbolLookup.libraryLookup(Path.of(szlibrary), Arena.global());
        try
        {
            MethodHandle backend = linker.downcallHandle(lookup.find("tfb_backend").orElseThrow(), FunctionDescriptor.of(ADDRESS));
            String szbackend = ((MemorySegment) backend.invokeExact()).reinterpret(64).getString(0);
            System.err.println("tensorfb: loaded " + szlibrary + " (backend " + szbackend + ")");
        }
        catch (Throwable t)
        {
            throw new RuntimeException("tensorfb: cannot call tfb_backend in " + szlibrary, t);
        }
        FunctionDescriptor estep = FunctionDescriptor.of(JAVA_INT,
                JAVA_INT, ADDRESS,                              // numtime, obs
                JAVA_INT, ADDRESS, ADDRESS, ADDRESS,            // numruns, runcombo, runfirst, runlength
                JAVA_INT, JAVA_INT,                             // numstates, numcombo
                ADDRESS, ADDRESS, ADDRESS,                      // emissionproducts, probinit, transitionprobs
                ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS);   // gammaobservedsum, sxi, gamma0, gamma, loglike
        return linker.downcallHandle(lookup.find("tfb_estep").orElseThrow(), estep, Linker.Option.critical(true));
    }

    /** A heap array as a native pointer argument, NULL for null. */
    private static MemorySegment of(double[] array)
    {
        return (array == null) ? MemorySegment.NULL : MemorySegment.ofArray(array);
    }

    private static double[] grow(double[] array, int nsize)
    {
        return (array.length >= nsize) ? array : new double[nsize];
    }

    /**
     * TensorForwardBackward.estep in the native library: true with the log-likelihood in dloglike[0] and the
     * outputs added to or written as the Java kernel does, false if the caller has to run the Java kernel.
     */
    static boolean estep(int[] obs, TensorForwardBackward.Runs runs, double[][] emissionproducts, double[] probinit,
                         double[][] transitionprobs, double[][] gammaObservedSum, double[][] sxi, double[] gamma0,
                         double[][] gamma, double[] dloglike)
    {
        if (!benabled)
        {
            return false;
        }
        int numstates = probinit.length;
        int numcombo = emissionproducts.length;
        int numtime = obs.length;
        Buffers buffers = BUFFERS.get();

        // inputs: the double[][] arrays flattened
        buffers.emissionproducts = grow(buffers.emissionproducts, numcombo * numstates);
        for (int nc = 0; nc < numcombo; nc++)
        {
            System.arraycopy(emissionproducts[nc], 0, buffers.emissionproducts, nc * numstates, numstates);
        }
        buffers.transitionprobs = grow(buffers.transitionprobs, numstates * numstates);
        for (int ni = 0; ni < numstates; ni++)
        {
            System.arraycopy(transitionprobs[ni], 0, buffers.transitionprobs, ni * numstates, numstates);
        }
        // outputs that are double[][] here: flat buffers, copied back below; the running totals go in with their values
        double[] gammaobservedsum = null;
        if (gammaObservedSum != null)
        {
            gammaobservedsum = buffers.gammaobservedsum = grow(buffers.gammaobservedsum, numcombo * numstates);
            for (int nc = 0; nc < numcombo; nc++)
            {
                System.arraycopy(gammaObservedSum[nc], 0, gammaobservedsum, nc * numstates, numstates);
            }
        }
        double[] sxiflat = null;
        if (sxi != null)
        {
            sxiflat = buffers.sxi = grow(buffers.sxi, numstates * numstates);
            for (int ni = 0; ni < numstates; ni++)
            {
                System.arraycopy(sxi[ni], 0, sxiflat, ni * numstates, numstates);
            }
        }
        double[] gammaflat = null;
        if (gamma != null)
        {
            gammaflat = buffers.gamma = grow(buffers.gamma, numtime * numstates);
        }

        int nstatus;
        try
        {
            nstatus = (int) ESTEP.invokeExact(numtime, MemorySegment.ofArray(obs),
                    runs.combo.length, MemorySegment.ofArray(runs.combo), MemorySegment.ofArray(runs.first),
                    MemorySegment.ofArray(runs.length),
                    numstates, numcombo,
                    MemorySegment.ofArray(buffers.emissionproducts), MemorySegment.ofArray(probinit),
                    MemorySegment.ofArray(buffers.transitionprobs),
                    of(gammaobservedsum), of(sxiflat), of(gamma0), of(gammaflat), MemorySegment.ofArray(dloglike));
        }
        catch (Throwable t)
        {
            throw new RuntimeException("tensorfb: tfb_estep failed", t);
        }
        if (nstatus == TFB_NOT_IMPLEMENTED)
        {
            if (benabled)
            {
                benabled = false;
                System.err.println("tensorfb: the library has no tfb_estep kernel yet, using the Java kernel");
            }
            return false;
        }
        if (nstatus != TFB_OK)
        {
            throw new RuntimeException("tensorfb: tfb_estep returned error " + nstatus);
        }

        // the updated running totals and the posteriors back into the double[][] arrays
        if (gammaObservedSum != null)
        {
            for (int nc = 0; nc < numcombo; nc++)
            {
                System.arraycopy(gammaobservedsum, nc * numstates, gammaObservedSum[nc], 0, numstates);
            }
        }
        if (sxi != null)
        {
            for (int ni = 0; ni < numstates; ni++)
            {
                System.arraycopy(sxiflat, ni * numstates, sxi[ni], 0, numstates);
            }
        }
        if (gamma != null)
        {
            for (int nt = 0; nt < numtime; nt++)
            {
                System.arraycopy(gammaflat, nt * numstates, gamma[nt], 0, numstates);
            }
        }
        return true;
    }
}
