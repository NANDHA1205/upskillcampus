import java.io.*;
import java.util.*;
import java.text.DecimalFormat;

/**
 * PredictiveMaintenance.java
 *
 * Single-file demo: simulate vibration data -> preprocess -> window -> feature extraction -> anomaly detection
 *
 * No external libraries required.
 *
 * Author: ChatGPT (for your Smart City PdM project)
 * Date: 2025
 */
public class PredictiveMaintenance {
    public static void main(String[] args) throws Exception {
        Config cfg = new Config();

        System.out.println("Predictive Maintenance demo starting...");
        System.out.println("Sampling rate: " + cfg.SAMPLE_RATE_HZ + " Hz, duration: " + cfg.DURATION_SEC + " s");

        // 1) Simulate sensor stream (time-series)
        double[] ts = SensorSimulator.simulate(cfg);

        // 2) Optional: save raw data to CSV for inspection
        Utils.saveTimeSeriesCSV("raw_vibration.csv", ts, cfg.SAMPLE_RATE_HZ);

        // 3) Preprocess (DC remove)
        double[] pre = SignalProcessor.removeDC(ts);

        // 4) Windowing & feature extraction
        List<WindowFeatures> allFeatures = FeatureExtractor.extractFeaturesSliding(pre, cfg);

        // 5) Partition baseline (first N windows from healthy segment)
        List<WindowFeatures> baseline = selectBaseline(allFeatures, cfg.BASELINE_WINDOWS);

        // 6) Compute baseline mean & covariance (for Mahalanobis)
        double[] mean = AnomalyDetector.computeMean(baseline);
        double[][] cov = AnomalyDetector.computeCovariance(baseline, mean);
        double[][] covInv = AnomalyDetector.inverse(cov);

        // 7) Score all windows and mark anomalies
        for (WindowFeatures w : allFeatures) {
            double[] fv = w.toFeatureArray();
            double md = AnomalyDetector.mahalanobisDistance(fv, mean, covInv);
            w.mahalanobis = md;
            w.anomaly = md > cfg.MAHALANOBIS_THRESHOLD; // threshold configurable
        }

        // 8) Save outputs
        Utils.saveFeaturesCSV("features_all.csv", allFeatures);
        Utils.saveFeaturesCSV("features_baseline.csv", baseline);
        Utils.saveResultsCSV("results.csv", allFeatures);

        System.out.println("Done. Files produced: raw_vibration.csv, features_all.csv, features_baseline.csv, results.csv");
        System.out.println("Open results.csv to inspect Mahalanobis scores and anomaly flags.");
    }

    // Select first N windows labelled HEALTHY as baseline
    static List<WindowFeatures> selectBaseline(List<WindowFeatures> all, int baselineWindows) {
        List<WindowFeatures> res = new ArrayList<>();
        int count = 0;
        for (WindowFeatures w : all) {
            if ("HEALTHY".equals(w.label)) {
                res.add(w);
                count++;
                if (count >= baselineWindows) break;
            }
        }
        if (res.size() < baselineWindows) {
            System.err.println("Warning: baseline windows available < requested. Using " + res.size());
        }
        return res;
    }

    // ---------------- CONFIG ----------------
    static class Config {
        final int SAMPLE_RATE_HZ = 2000; // samples/sec
        final int DURATION_SEC = 30;     // total seconds to simulate
        final int WINDOW_MS = 1024;      // window length in ms (approx)
        final int WINDOW_SAMPLES = (int)Math.round(SAMPLE_RATE_HZ * (WINDOW_MS/1000.0));
        final int WINDOW_STEP_SAMPLES = WINDOW_SAMPLES / 2; // 50% overlap
        final int BASELINE_WINDOWS = 20; // number of healthy windows used for baseline
        final double MAHALANOBIS_THRESHOLD = 15.0; // tune this; higher => fewer anomalies

        // Simulation parameters
        final double BASE_AMPL = 1.0; // healthy amplitude
        final double NOISE_STD = 0.05;
        final int FAULT_INJECTION_SEC = 15; // at this second, inject fault
        final double FAULT_AMPL_MULT = 2.5; // amplitude multiplier during fault
        final double FAULT_EXTRA_HARMONIC = 0.6; // extra harmonic amplitude to mimic fault
    }

    // ---------------- Sensor Simulator ----------------
    static class SensorSimulator {
        // Simulate a mixture of sinusoids + noise. Inject a fault at a time point (increase amplitude + harmonic).
        static double[] simulate(Config cfg) {
            int N = cfg.SAMPLE_RATE_HZ * cfg.DURATION_SEC;
            double[] x = new double[N];
            Random rnd = new Random(1);

            // base rotational frequency (Hz) - e.g., motor at 60 Hz fundamental
            double f0 = 60.0;
            for (int i = 0; i < N; i++) {
                double t = i / (double)cfg.SAMPLE_RATE_HZ;

                // base components (healthy)
                double v = cfg.BASE_AMPL * Math.sin(2 * Math.PI * f0 * t)
                         + 0.4 * Math.sin(2 * Math.PI * 2 * f0 * t) // small harmonic
                         + 0.2 * Math.sin(2 * Math.PI * 3.2 * f0 * t * 0.98); // irregular harmonic

                // small random fluctuations
                v += cfg.NOISE_STD * rnd.nextGaussian();

                // fault injection after a time
                if (t >= cfg.FAULT_INJECTION_SEC) {
                    // simulate increasing amplitude and an extra harmonic (bearing defect / misalignment)
                    v *= cfg.FAULT_AMPL_MULT;
                    v += cfg.FAULT_EXTRA_HARMONIC * Math.sin(2 * Math.PI * 7 * f0 * t);
                    // and additional impulsive component
                    if (rnd.nextDouble() < 0.01) {
                        v += 0.7 * (rnd.nextGaussian());
                    }
                }
                x[i] = v;
            }
            return x;
        }
    }

    // ---------------- Signal Processing ----------------
    static class SignalProcessor {
        // Remove DC offset (mean)
        static double[] removeDC(double[] x) {
            double sum = 0.0;
            for (double v : x) sum += v;
            double mean = sum / x.length;
            double[] y = new double[x.length];
            for (int i = 0; i < x.length; i++) y[i] = x[i] - mean;
            return y;
        }

        // Simple low-pass filter (single-pole IIR) - optional, not used by default
        static double[] lowpass(double[] x, double sampleRate, double cutoffHz) {
            double rc = 1.0/(2*Math.PI*cutoffHz);
            double dt = 1.0/sampleRate;
            double alpha = dt/(rc+dt);
            double[] y = new double[x.length];
            y[0] = x[0];
            for (int i = 1; i < x.length; i++) {
                y[i] = y[i-1] + alpha*(x[i]-y[i-1]);
            }
            return y;
        }
    }

    // ---------------- Feature extraction ----------------
    static class FeatureExtractor {
        // Sliding windows feature extraction
        static List<WindowFeatures> extractFeaturesSliding(double[] x, Config cfg) {
            List<WindowFeatures> list = new ArrayList<>();
            int N = x.length;
            int wlen = cfg.WINDOW_SAMPLES;
            int step = cfg.WINDOW_STEP_SAMPLES;
            int idx = 0;
            int windowNo = 0;
            while (idx + wlen <= N) {
                double[] win = Arrays.copyOfRange(x, idx, idx + wlen);
                WindowFeatures wf = computeWindowFeatures(win, cfg);
                wf.windowIndex = windowNo++;
                // label based on simulation time for convenience
                double winMidTimeSec = (idx + wlen/2.0)/cfg.SAMPLE_RATE_HZ;
                wf.label = (winMidTimeSec >= cfg.FAULT_INJECTION_SEC) ? "FAULTY" : "HEALTHY";
                list.add(wf);
                idx += step;
            }
            return list;
        }

        // Compute features for a single window
        static WindowFeatures computeWindowFeatures(double[] win, Config cfg) {
            WindowFeatures wf = new WindowFeatures();
            wf.count = win.length;
            wf.rms = rms(win);
            wf.peak = peak(win);
            wf.skewness = skewness(win);
            wf.kurtosis = kurtosis(win);
            // Spectral features via FFT
            Complex[] spectrum = FFT.fftReal(win);
            double[] mags = new double[spectrum.length/2];
            for (int k = 0; k < mags.length; k++) {
                mags[k] = Math.hypot(spectrum[k].re, spectrum[k].im);
            }
            wf.spectralCentroid = spectralCentroid(mags, cfg.SAMPLE_RATE_HZ);
            wf.bandEnergyLow = bandEnergy(mags, cfg.SAMPLE_RATE_HZ, 0, 200);
            wf.bandEnergyMid = bandEnergy(mags, cfg.SAMPLE_RATE_HZ, 200, 1000);
            wf.bandEnergyHigh = bandEnergy(mags, cfg.SAMPLE_RATE_HZ, 1000, cfg.SAMPLE_RATE_HZ/2);
            // Composite health index (simple normalized combination)
            wf.healthIndex = wf.rms * 0.5 + wf.kurtosis * 0.3 + wf.spectralCentroid * 0.2;
            return wf;
        }

        static double rms(double[] a) {
            double s = 0.0;
            for (double v : a) s += v*v;
            return Math.sqrt(s / a.length);
        }

        static double peak(double[] a) {
            double p = 0.0;
            for (double v : a) p = Math.max(p, Math.abs(v));
            return p;
        }

        static double mean(double[] a) {
            double s = 0.0;
            for (double v : a) s += v;
            return s / a.length;
        }

        static double variance(double[] a) {
            double m = mean(a);
            double s = 0.0;
            for (double v : a) s += (v-m)*(v-m);
            return s / a.length;
        }

        static double skewness(double[] a) {
            double m = mean(a);
            double sdev = Math.sqrt(variance(a));
            if (sdev == 0) return 0;
            double k = 0.0;
            for (double v : a) k += Math.pow((v-m)/sdev, 3);
            return k / a.length;
        }

        static double kurtosis(double[] a) {
            double m = mean(a);
            double sdev = Math.sqrt(variance(a));
            if (sdev == 0) return 0;
            double k = 0.0;
            for (double v : a) k += Math.pow((v-m)/sdev, 4);
            return k / a.length - 3.0; // excess kurtosis
        }

        // spectral centroid (Hz)
        static double spectralCentroid(double[] mags, int sampleRate) {
            double num = 0.0;
            double den = 0.0;
            int N = mags.length*2; // original window size approx
            double binHz = sampleRate/(double)(N);
            for (int k = 0; k < mags.length; k++) {
                double f = k * binHz;
                num += f * mags[k];
                den += mags[k];
            }
            if (den == 0) return 0;
            return num / den;
        }

        // compute energy in a frequency band [f1,f2]
        static double bandEnergy(double[] mags, int sampleRate, double f1, double f2) {
            int N = mags.length*2;
            double binHz = sampleRate/(double)(N);
            int k1 = Math.max(0, (int)Math.floor(f1/binHz));
            int k2 = Math.min(mags.length-1, (int)Math.ceil(f2/binHz));
            double s = 0.0;
            for (int k = k1; k <= k2; k++) s += mags[k]*mags[k];
            return s;
        }
    }

    // ---------------- WindowFeatures ----------------
    static class WindowFeatures {
        int windowIndex;
        int count;
        double rms, peak, skewness, kurtosis;
        double spectralCentroid, bandEnergyLow, bandEnergyMid, bandEnergyHigh;
        double healthIndex;
        String label = "UNKNOWN"; // HEALTHY or FAULTY
        double mahalanobis = 0.0;
        boolean anomaly = false;

        double[] toFeatureArray() {
            return new double[] { rms, peak, skewness, kurtosis, spectralCentroid, bandEnergyLow, bandEnergyMid, bandEnergyHigh, healthIndex };
        }
    }

    // ---------------- Anomaly Detector (Mahalanobis) ----------------
    static class AnomalyDetector {
        // compute mean vector
        static double[] computeMean(List<WindowFeatures> list) {
            int d = list.get(0).toFeatureArray().length;
            double[] mean = new double[d];
            for (WindowFeatures w : list) {
                double[] f = w.toFeatureArray();
                for (int i = 0; i < d; i++) mean[i] += f[i];
            }
            for (int i = 0; i < d; i++) mean[i] /= list.size();
            return mean;
        }

        // compute covariance matrix (dxd)
        static double[][] computeCovariance(List<WindowFeatures> list, double[] mean) {
            int d = mean.length;
            double[][] cov = new double[d][d];
            for (WindowFeatures w : list) {
                double[] f = w.toFeatureArray();
                for (int i = 0; i < d; i++) {
                    for (int j = 0; j < d; j++) {
                        cov[i][j] += (f[i] - mean[i]) * (f[j] - mean[j]);
                    }
                }
            }
            for (int i = 0; i < d; i++) {
                for (int j = 0; j < d; j++) {
                    cov[i][j] /= (list.size() - 1.0);
                }
            }
            // regularize diagonal to avoid singular matrix
            double eps = 1e-8;
            for (int i = 0; i < d; i++) cov[i][i] += eps;
            return cov;
        }

        // Mahalanobis distance squared
        static double mahalanobisDistance(double[] x, double[] mean, double[][] covInv) {
            int d = mean.length;
            double[] diff = new double[d];
            for (int i = 0; i < d; i++) diff[i] = x[i] - mean[i];
            // compute diff^T * covInv * diff
            double[] tmp = new double[d];
            for (int i = 0; i < d; i++) {
                double s = 0.0;
                for (int j = 0; j < d; j++) s += covInv[i][j] * diff[j];
                tmp[i] = s;
            }
            double md2 = 0.0;
            for (int i = 0; i < d; i++) md2 += diff[i] * tmp[i];
            return Math.sqrt(Math.max(0, md2));
        }

        // matrix inverse (Gaussian elimination). Assumes square and invertible (regularized).
        static double[][] inverse(double[][] a) {
            int n = a.length;
            double[][] A = new double[n][n];
            double[][] I = new double[n][n];
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { A[i][j] = a[i][j]; I[i][j] = (i==j)?1.0:0.0; }
            for (int i = 0; i < n; i++) {
                // pivot
                int piv = i;
                for (int r = i+1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
                if (piv != i) { double[] tmp = A[i]; A[i] = A[piv]; A[piv] = tmp; tmp = I[i]; I[i] = I[piv]; I[piv] = tmp; }
                double diag = A[i][i];
                if (Math.abs(diag) < 1e-12) throw new RuntimeException("Matrix singular during inversion");
                for (int j = 0; j < n; j++) { A[i][j] /= diag; I[i][j] /= diag; }
                // eliminate others
                for (int r = 0; r < n; r++) if (r != i) {
                    double factor = A[r][i];
                    for (int j = 0; j < n; j++) {
                        A[r][j] -= factor * A[i][j];
                        I[r][j] -= factor * I[i][j];
                    }
                }
            }
            return I;
        }
    }

    // ---------------- Utils ----------------
    static class Utils {
        static void saveTimeSeriesCSV(String fname, double[] arr, int sampleRate) throws Exception {
            try (PrintWriter pw = new PrintWriter(new FileWriter(fname))) {
                pw.println("sample_index,time_sec,accel");
                DecimalFormat df = new DecimalFormat("#.######");
                for (int i = 0; i < arr.length; i++) {
                    double t = i / (double)sampleRate;
                    pw.println(i + "," + df.format(t) + "," + df.format(arr[i]));
                }
            }
        }

        static void saveFeaturesCSV(String fname, List<WindowFeatures> list) throws Exception {
            try (PrintWriter pw = new PrintWriter(new FileWriter(fname))) {
                pw.println("windowIndex,count,rms,peak,skewness,kurtosis,spectralCentroid,bandEnergyLow,bandEnergyMid,bandEnergyHigh,healthIndex,label");
                DecimalFormat df = new DecimalFormat("#.######");
                for (WindowFeatures w : list) {
                    pw.print(w.windowIndex + "," + w.count + ",");
                    pw.print(df.format(w.rms) + "," + df.format(w.peak) + "," + df.format(w.skewness) + "," + df.format(w.kurtosis) + ",");
                    pw.print(df.format(w.spectralCentroid) + "," + df.format(w.bandEnergyLow) + "," + df.format(w.bandEnergyMid) + "," + df.format(w.bandEnergyHigh) + ",");
                    pw.print(df.format(w.healthIndex) + "," + w.label + "\n");
                }
            }
        }

        static void saveResultsCSV(String fname, List<WindowFeatures> list) throws Exception {
            try (PrintWriter pw = new PrintWriter(new FileWriter(fname))) {
                pw.println("windowIndex,count,rms,peak,skewness,kurtosis,spectralCentroid,bandEnergyLow,bandEnergyMid,bandEnergyHigh,healthIndex,label,mahalanobis,anomaly");
                DecimalFormat df = new DecimalFormat("#.######");
                for (WindowFeatures w : list) {
                    pw.print(w.windowIndex + "," + w.count + ",");
                    pw.print(df.format(w.rms) + "," + df.format(w.peak) + "," + df.format(w.skewness) + "," + df.format(w.kurtosis) + ",");
                    pw.print(df.format(w.spectralCentroid) + "," + df.format(w.bandEnergyLow) + "," + df.format(w.bandEnergyMid) + "," + df.format(w.bandEnergyHigh) + ",");
                    pw.print(df.format(w.healthIndex) + "," + w.label + ",");
                    pw.print(df.format(w.mahalanobis) + "," + (w.anomaly ? "1":"0") + "\n");
                }
            }
        }
    }

    // ---------------- Minimal FFT (real input) ----------------
    static class FFT {
        // Basic Cooley-Tukey iterative radix-2 FFT for real input. Returns complex spectrum length N (same as input length).
        // For performance and simplicity, N must be power of two; we zero-pad/truncate in usage.
        static Complex[] fftReal(double[] realIn) {
            int n0 = realIn.length;
            int n = 1;
            while (n < n0) n <<= 1;
            if (n != n0) {
                // pad to next power of two
                double[] padded = new double[n];
                System.arraycopy(realIn, 0, padded, 0, realIn.length);
                for (int i = realIn.length; i < n; i++) padded[i] = 0.0;
                realIn = padded;
            }
            Complex[] x = new Complex[n];
            for (int i = 0; i < n; i++) x[i] = new Complex(realIn[i], 0.0);
            fft(x);
            return x;
        }

        static void fft(Complex[] x) {
            int n = x.length;
            int bits = Integer.numberOfTrailingZeros(n);
            // bit-reverse
            for (int i = 0; i < n; i++) {
                int r = Integer.reverse(i) >>> (32 - bits);
                if (r > i) {
                    Complex tmp = x[i]; x[i] = x[r]; x[r] = tmp;
                }
            }
            for (int len = 2; len <= n; len <<= 1) {
                double ang = -2*Math.PI/len;
                Complex wlen = new Complex(Math.cos(ang), Math.sin(ang));
                for (int i = 0; i < n; i += len) {
                    Complex w = new Complex(1,0);
                    for (int j = 0; j < len/2; j++) {
                        Complex u = x[i+j];
                        Complex v = x[i+j+len/2].mul(w);
                        x[i+j] = u.add(v);
                        x[i+j+len/2] = u.sub(v);
                        w = w.mul(wlen);
                    }
                }
            }
        }
    }

    // ---------------- Complex number ----------------
    static class Complex {
        double re, im;
        Complex(double r, double i) { re = r; im = i; }
        Complex add(Complex b) { return new Complex(re+b.re, im+b.im); }
        Complex sub(Complex b) { return new Complex(re-b.re, im-b.im); }
        Complex mul(Complex b) { return new Complex(re*b.re - im*b.im, re*b.im + im*b.re); }
    }
}
