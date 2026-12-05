// cli.mt — the `landlord` binary: version banner, demo tour, self-test
// suite and micro-benchmarks.
//
//   landlord demo        run a quick tour of every module
//   landlord selftest    run the built-in assertion suite (~90 checks)
//   landlord bench       micro-benchmarks of the hot paths
//   landlord version     print version information
//   landlord help        usage

import "lib" as ll;
import "rand" as rnd;
import "stats" as stats;
import "numerics" as num;
import "core" as core;
import "ops" as ops;
import "manip" as manip;
import "format" as fmt;
import "nn" as nn;
import { Dense, ReLU, Sigmoid, Tanh, Softmax, Dropout, BatchNorm, LayerNorm, Embedding, Flatten, Sequential, Conv2D, Attention, DataLoader, SGD, Adam } from "nn";

// ---------------------------------------------------------------------------
// assertion plumbing
// ---------------------------------------------------------------------------

let t_pass: int = 0;
let t_fail: int = 0;

fn check(label: string, cond: bool) {
    if cond {
        t_pass += 1;
    } else {
        t_fail += 1;
        println("  FAIL  " + label);
    }
}

fn check_eq(label: string, got, want) {
    if string(got) == string(want) {
        t_pass += 1;
    } else {
        t_fail += 1;
        println("  FAIL  " + label + "  got=" + string(got) + " want=" + string(want));
    }
}

fn check_close(label: string, got: float, want: float) {
    if num.isclose(got, want, 1.0e-6, 1.0e-8) {
        t_pass += 1;
    } else {
        t_fail += 1;
        println("  FAIL  " + label + "  got=" + string(got) + " want=" + string(want));
    }
}

fn reset_counts() {
    t_pass = 0;
    t_fail = 0;
}

// ---------------------------------------------------------------------------
// commands
// ---------------------------------------------------------------------------

fn cmd_version() {
    println("landlord " + core.LL_VERSION + " (data manipulation & scientific computing)");
    println("spid3r toolchain " + toolchain_version());
    println("modules: core ops manip indexing reduce linalg stats distributions");
    println("         tests timeseries signal numerics optimize ml nn rand format dataframe");
    println("         creation advanced ufunc aggx random linalgx fftx poly npyio");
}

fn toolchain_version() -> string {
    let info = spid3rinfo();
    if info.has("Spid3r") {
        let sub = info["Spid3r"];
        if sub.has("Spid3r version") {
            return string(sub["Spid3r version"]);
        }
    }
    return "unknown";
}

fn cmd_help() {
    println("landlord — data manipulation & scientific computing for Spid3r");
    println("");
    println("USAGE:");
    println("  landlord demo        quick tour of every module");
    println("  landlord selftest    built-in assertion suite");
    println("  landlord bench       micro-benchmarks");
    println("  landlord version     version information");
    println("  landlord help        this message");
    println("");
    println("LIBRARY:");
    println("  import \"landlord/lib\" as ll;");
}

fn cmd_demo() {
    println("landlord demo — every module in ~50 lines");
    println("");

    // construction
    let a = ll.array(list(list(1, 2, 3), list(4, 5, 6)), null);
    println("array 2x3 (dtype " + a.dtype + "):");
    println(a.str());

    let f = ll.arange(0.0, 1.01, 0.25);
    println("arange: " + f.str());

    // vectorized ops with broadcasting
    let scaled = ll.add(ll.multiply(a, 10.0), ll.array(list(1, 0, -1), null));
    println("a*10 + [1,0,-1]:");
    println(scaled.str());

    // ufuncs
    println("exp(linspace): " + ll.exp(ll.linspace(0.0, 2.0, 5, true)).str());
    println("sqrt: " + ll.sqrt(ll.array(list(1.0, 4.0, 9.0, 16.0), null)).str());

    // reductions
    println("sum=" + string(ll.sum(a, null)) + " mean=" + string(ll.mean(a, null)) + " max=" + string(ll.max(a, null)));

    // linear algebra
    let m = ll.array(list(list(4.0, 1.0), list(2.0, 3.0)), null);
    println("det=" + string(ll.det(m)) + " solve([1,2])=" + ll.solve(m, ll.array(list(1.0, 2.0), null)).str());
    println("eigenvalues (symmetric): " + ll.eig(ll.array(list(list(2.0, 1.0), list(1.0, 2.0)), null)).unwrap()["values"].str());

    // statistics
    let data = ll.array(list(7.0, 3.0, 9.0, 3.0, 5.0, 8.0), null);
    println("median=" + string(ll.median(data)) + " std=" + string(ll.std(data, 1)) + " q75=" + string(ll.percentile(data, 75.0)));
    let h = ll.hist(data, 3);
    println("hist counts=" + h.unwrap()["counts"].str());

    // randomness
    rnd.set_seed(2026);
    println("seeded normals: " + rnd.normal_array(list(4)).str());

    // numerics
    println("fft magnitude peak: " + string(ll.max(ll.fft_mag(ll.fft(ll.array(list(1.0, 0.0, 0.0, 0.0), null))), null)));
    println("polyfit degree 1: " + ll.polyfit(ll.array(list(0.0, 1.0, 2.0), null), ll.array(list(1.0, 3.0, 5.0), null), 1).str());
    println("trapz(sin, 0..pi) = " + string(ll.trapz(ll.sin(ll.linspace(0.0, ll.PI, 2000, true)), ll.linspace(0.0, ll.PI, 2000, true))));

    // advanced indexing & N-D reductions
    let cube = ll.arange(0.0, 24.0, 1.0).reshape(list(2, 3, 4));
    println("slice(cube, [null, 1, 1..3]): " + ll.slice(cube, list(null, 1, list(1, 3))).str());
    println("sum over axis 2: " + ll.sum(cube, 2).str());
    println("mean over axis 0, keepdims: " + ll.shape_str(ll.mean(cube, 0, true).shape));

    // SVD & least squares
    let sv = ll.svd(ll.array(list(list(3.0, 0.0), list(0.0, -4.0)), null)).unwrap();
    println("singular values: " + sv["s"].str());
    let fit = ll.lstsq(
        ll.array(list(list(1.0, 1.0), list(1.0, 2.0), list(1.0, 3.0)), null),
        ll.array(list(6.0, 9.0, 12.0), null)
    ).unwrap();
    println("lstsq fit y = " + string(fit["x"].data[0]) + " + " + string(fit["x"].data[1]) + " x");

    // signal processing
    let noisy = ll.array(list(1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0), null);
    println("moving median(3): " + ll.moving_median(noisy, 3).str());
    println("peaks: " + ll.find_peaks(noisy, null, 1).unwrap()["indices"].str());
    println("hann(5): " + ll.hann(5).str());

    // optimisation
    let best = ll.nelder_mead(fn(v) {
        return (v[0] - 3.0) * (v[0] - 3.0) + (v[1] + 1.0) * (v[1] + 1.0);
    }, list(0.0, 0.0), 1.0e-10, 500).unwrap();
    println("nelder-mead min at " + string(best["x"]) + " f=" + string(best["fx"]));

    // inference: is the difference real?
    let grp_a = ll.array(list(12.0, 15.0, 9.0, 18.0, 11.0, 14.0), null);
    let grp_b = ll.array(list(20.0, 22.0, 19.0, 25.0, 21.0, 23.0), null);
    let tt = ll.t_test_ind(grp_a, grp_b).unwrap();
    println("welch t=" + ll.fmt_float(tt["t"], 3) + " p=" + ll.fmt_float(tt["p"], 6));
    let ci = ll.mean_ci(grp_a, 0.95).unwrap();
    println("mean " + ll.fmt_float(ci["mean"], 2) + " 95% CI [" + ll.fmt_float(ci["lo"], 2) + ", " + ll.fmt_float(ci["hi"], 2) + "]");

    // modelling: split, scale, fit, evaluate
    let mx = ll.array(list(
        list(1.0, 0.0), list(2.0, 1.0), list(3.0, 0.5),
        list(4.0, 2.0), list(5.0, 1.5), list(6.0, 0.0)
    ), null);
    let my = ll.array(list(5.0, 6.0, 8.5, 9.0, 11.5, 15.0), null);
    let fit_m = ll.ols(mx, my, true).unwrap();
    println("ols coef=" + fit_m["coef"].str() + " r2=" + ll.fmt_float(fit_m["r2"], 4));
    let km = ll.kmeans(mx, 2, 50, 3, 1.0e-8).unwrap();
    println("kmeans labels=" + km["labels"].str());

    // dataframe
    let df = ll.dataframe(map(
        "city", list("berlin", "tokyo", "lima", "oslo"),
        "pop_m", list(3.6, 37.4, 9.7, 0.7),
        "continent", list("eu", "asia", "sa", "eu")
    ));
    println("");
    println("DataFrame:");
    println(df.str());
    let grouped = df.groupby("continent", map("total_pop", fn(rows) {
        let s = 0.0;
        let i = 0;
        while i < len(rows) {
            s += float(rows[i]["pop_m"]);
            i += 1;
        }
        return s;
    }));
    println("");
    println("groupby continent -> total_pop:");
    println(grouped.str());
}

fn cmd_selftest() {
    reset_counts();
    test_core();
    test_ops();
    test_manip();
    test_axis();
    test_indexing();
    test_reduce();
    test_linalg();
    test_stats();
    test_distributions();
    test_distributions2();
    test_inference();
    test_descriptives();
    test_hypothesis();
    test_timeseries();
    test_diagnostics();
    test_signal();
    test_numerics();
    test_optimize();
    test_ml();
    test_nn();
    test_rand();
    test_format();
    test_dataframe();
    test_numpy_surface();
    println("");
    println("selftest: " + string(t_pass) + " passed, " + string(t_fail) + " failed");
    if t_fail > 0 {
        throw "selftest failed with " + string(t_fail) + " failing checks";
    }
}

fn test_core() {
    println("[core]");
    let a = ll.array(list(list(1, 2), list(3, 4)), null);
    check_eq("array dtype inferred int", a.dtype, "int");
    check_eq("array shape", ll.shape_str(a.shape), "(2, 2)");
    check_eq("get2", ll.get2(a, 1, 0), "3");
    check_eq("negative index", a.at(list(-1, -1)), "4");
    let f = ll.array(list(1.5, 2.5), null);
    check_eq("float dtype", f.dtype, "float");
    let b = ll.array(list(true, false), null);
    check_eq("bool dtype", b.dtype, "bool");
    check_eq("zeros", ll.zeros(list(2, 3)).size(), "6");
    check_eq("eye diag", ll.get2(ll.eye(3, null), 1, 1), "1.0");
    check_eq("linspace endpoint", ll.get1(ll.linspace(0.0, 2.0, 5, true), 4), "2.0");
    check_eq("arange int", ll.arange(0, 6, 2).dtype, "int");
    check_eq("reshape total", ll.reshape(a, list(4)).size(), "4");
    check_eq("astype", ll.astype(f, "int").dtype, "int");
    check_eq("item", ll.array(list(42), null).item(), "42");
    check_eq("is_array scalar", ll.is_array(5), "false");
    check_eq("is_array arr", ll.is_array(a), "true");
    check_eq("same_shape", ll.same_shape(a, ll.zeros(list(2, 2))), "true");
    check_eq("to_list", string(a.to_list()), "[[1, 2], [3, 4]]");
    check_eq("row", ll.row(a, 1).str(), "[3, 4]");
    check_eq("col", ll.col(a, 0).str(), "[1, 3]");
}

fn test_ops() {
    println("[ops]");
    let a = ll.array(list(1.0, 2.0, 3.0), null);
    let b = ll.array(list(10.0, 20.0, 30.0), null);
    check_eq("add", ll.add(a, b).str(), "[11.0, 22.0, 33.0]");
    check_eq("scalar broadcast", ll.multiply(a, 3.0).str(), "[3.0, 6.0, 9.0]");
    check_eq("row broadcast", ll.add(ll.zeros(list(2, 2)), ll.array(list(1, 2), null)).str(), "[[1.0, 2.0]\n [1.0, 2.0]]");
    check_eq("divide by zero -> inf", ll.divide(ll.array(list(1.0), null), ll.array(list(0.0), null)).str(), "[inf]");
    check_eq("0/0 -> nan", ll.isnan(ll.divide(ll.zeros(list(1)), ll.zeros(list(1)))).str(), "[true]");
    check_eq("comparison dtype", ll.greater(a, 1.5).dtype, "bool");
    check_eq("equal", ll.equal(a, ll.array(list(1.0, 9.0, 3.0), null)).str(), "[true, false, true]");
    check_eq("bool arithmetic", ll.add(ll.array(list(true, false), null), ll.array(list(true, true), null)).str(), "[2, 1]");
    check_eq("logical_and", ll.logical_and(ll.greater(a, 1.0), ll.less(a, 3.0)).str(), "[false, true, false]");
    check_eq("clip", ll.clip(a, 1.5, 2.5).str(), "[1.5, 2.0, 2.5]");
    check_close("sqrt", ll.get1(ll.sqrt(ll.array(list(2.0), null)), 0), 1.4142135623730951);
    check_close("sin(pi/2)", ll.get1(ll.sin(ll.array(list(ll.PI / 2.0), null)), 0), 1.0);
    check_eq("tanh large", ll.get1(ll.tanh(ll.array(list(100.0), null)), 0), "1.0");
    check_eq("all/any", string(ll.any(ll.greater(a, 2.5))) + "," + string(ll.all(ll.greater(a, 0.0))), "true,true");
    check_eq("map_fn", ll.map_fn(a, fn(x) { return x * x; }).str(), "[1.0, 4.0, 9.0]");
    check_eq("power int", ll.power(ll.array(list(2, 3), null), ll.array(list(3, 2), null)).str(), "[8, 9]");
    check_eq("negate", ll.negative(a).str(), "[-1.0, -2.0, -3.0]");
    check_eq("3d broadcast", ll.shape_str(ll.add(ll.zeros(list(2, 1, 3)), ll.zeros(list(1, 2, 1))).shape), "(2, 2, 3)");
}

fn test_manip() {
    println("[manip]");
    let a = ll.arange(0, 6, 1).reshape(list(2, 3));
    check_eq("transpose axes", ll.transpose_axes(a, list(1, 0)).str(), "[[0, 3]\n [1, 4]\n [2, 5]]");
    check_eq("reshape -1", ll.reshape(a, list(-1)).str(), "[0, 1, 2, 3, 4, 5]");
    check_eq("vstack", ll.vstack(list(ll.array(list(1, 2), null), ll.array(list(3, 4), null))).str(), "[[1, 2]\n [3, 4]]");
    check_eq("hstack", ll.hstack(list(ll.array(list(1, 2), null), ll.array(list(3, 4), null))).str(), "[1, 2, 3, 4]");
    check_eq("tile", ll.tile(ll.array(list(1, 2), null), list(1, 2)).str(), "[[1, 2, 1, 2]]");
    check_eq("tile flat", ll.tile(ll.array(list(1, 2), null), list(2)).str(), "[1, 2, 1, 2]");
    check_eq("repeat", ll.repeat(ll.array(list(1, 2), null), 2).str(), "[1, 1, 2, 2]");
    check_eq("flip", ll.flip(ll.array(list(1, 2, 3), null)).str(), "[3, 2, 1]");
    check_eq("roll", ll.roll(ll.array(list(1, 2, 3, 4), null), 1).str(), "[4, 1, 2, 3]");
    check_eq("pad", ll.pad(ll.array(list(1, 2, 3), null), 1, 9).str(), "[9, 1, 2, 3, 9]");
    check_eq("where", ll.where(ll.array(list(true, false), null), ll.array(list(1, 2), null), ll.array(list(10, 20), null)).str(), "[1, 20]");
    check_eq("take", ll.take(ll.array(list(5, 6, 7), null), ll.array(list(2, 0), null)).str(), "[7, 5]");
    check_eq("compress", ll.compress(ll.array(list(1, 2, 3), null), ll.array(list(true, false, true), null)).str(), "[1, 3]");
    check_eq("argsort", ll.argsort(ll.array(list(30.0, 10.0, 20.0), null)).str(), "[1, 2, 0]");
    check_eq("sort", ll.sort(ll.array(list(3.0, 1.0, 2.0), null)).str(), "[1.0, 2.0, 3.0]");
    check_eq("sort desc", ll.sort(ll.array(list(3.0, 1.0, 2.0), null), true).str(), "[3.0, 2.0, 1.0]");
    let ures = ll.unique_with_counts(ll.array(list(1, 1, 2), null));
    check_eq("unique vals", ures.unwrap()["values"].str(), "[1, 2]");
    check_eq("unique counts", ures.unwrap()["counts"].str(), "[2, 1]");
    check_eq("isin", ll.isin(ll.array(list(1, 5), null), ll.array(list(1), null)).str(), "[true, false]");
    check_eq("tril", ll.tril(ll.ones(list(2, 2))).str(), "[[1.0, 0.0]\n [1.0, 1.0]]");
    check_eq("squeeze", ll.squeeze(ll.ones(list(1, 3, 1))).str(), "[1.0, 1.0, 1.0]");
    check_eq("expand_dims", ll.expand_dims(ll.array(list(1, 2), null), 0).str(), "[[1, 2]]");
    check_eq("swapaxes", ll.swapaxes(ll.arange(0, 4, 1).reshape(list(2, 2)), 0, 1).str(), "[[0, 2]\n [1, 3]]");
    check_eq("nonzero", ll.nonzero(ll.array(list(0.0, 4.0, 0.0), null)).str(), "[1]");
    check_eq("append", ll.append(ll.array(list(1), null), ll.array(list(2, 3), null)).str(), "[1, 2, 3]");
    let del = ll.delete_at(ll.array(list(1, 2, 3), null), 1);
    check_eq("delete_at", del.unwrap()["array"].str(), "[1, 3]");
}

fn test_linalg() {
    println("[linalg]");
    let m = ll.array(list(list(4.0, 1.0), list(2.0, 3.0)), null);
    check_close("det", ll.det(m), 10.0);
    let inv = ll.inv(m);
    let prod = ll.matmul(m, inv);
    check_close("inv identity 0,0", ll.get2(prod, 0, 0), 1.0);
    check_close("inv identity 1,1", ll.get2(prod, 1, 1), 1.0);
    check_close("solve x0", ll.get1(ll.solve(m, ll.array(list(1.0, 2.0), null)), 0), 0.1);
    check_close("solve x1", ll.get1(ll.solve(m, ll.array(list(1.0, 2.0), null)), 1), 0.6);
    check_close("trace", ll.trace(m), 7.0);
    check_close("norm v2", ll.norm(ll.array(list(3.0, 4.0), null), null), 5.0);
    check_close("norm v1", ll.norm(ll.array(list(3.0, 4.0), null), 1), 7.0);
    let sym = ll.array(list(list(2.0, 1.0), list(1.0, 2.0)), null);
    let eig = ll.eig(sym);
    check_close("eig value 0", ll.get1(eig.unwrap()["values"], 0), 1.0);
    check_close("eig value 1", ll.get1(eig.unwrap()["values"], 1), 3.0);
    let qres = ll.qr(m);
    let qr_prod = ll.matmul(qres.unwrap()["q"], qres.unwrap()["r"]);
    check_close("QR rebuild 0,0", ll.get2(qr_prod, 0, 0), 4.0);
    check_close("QR rebuild 1,1", ll.get2(qr_prod, 1, 1), 3.0);
    check_eq("matrix_rank full", ll.matrix_rank(ll.eye(3, null)), "3");
    check_eq("matrix_rank deficient", ll.matrix_rank(ll.array(list(list(1.0, 2.0), list(2.0, 4.0)), null)), "1");
    let mp = ll.matrix_power(m, 2);
    check_close("matrix_power 0,0", ll.get2(mp, 0, 0), 18.0);
    check_close("cholesky l00", ll.get2(ll.cholesky(ll.array(list(list(4.0, 2.0), list(2.0, 3.0)), null)), 0, 0), 2.0);
    check_close("dot", ll.dot(ll.array(list(1.0, 2.0), null), ll.array(list(3.0, 4.0), null)), 11.0);
    check_eq("cross", ll.cross(ll.array(list(1.0, 0.0, 0.0), null), ll.array(list(0.0, 1.0, 0.0), null)).str(), "[0.0, 0.0, 1.0]");
    check_close("cond", ll.cond(sym), 3.0);
    check_close("diag trace", ll.trace(ll.diag(ll.array(list(1.0, 2.0, 3.0), null))), 6.0);
    // advanced decompositions
    let lu_res = ll.lu(m).unwrap();
    let pa = ll.matmul(lu_res["p"], m);
    let lu_prod = ll.matmul(lu_res["l"], lu_res["u"]);
    check_close("lu PA=LU", ll.max(ll.abs(ll.subtract(pa, lu_prod)), null), 0.0);
    let sv = ll.svd(ll.array(list(list(3.0, 0.0), list(0.0, -4.0)), null)).unwrap();
    check_eq("svd singular values", sv["s"].str(), "[4.0, 3.0]");
    let rec = ll.matmul(ll.matmul(sv["u"], ll.diag(sv["s"])), sv["vt"]);
    check_close("svd rebuild", ll.max(ll.abs(ll.subtract(rec, ll.array(list(list(3.0, 0.0), list(0.0, -4.0)), null))), null), 0.0);
    let pin = ll.pinv(ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null));
    check_eq("pinv shape", ll.shape_str(pin.shape), "(3, 2)");
    let fit_a = ll.array(list(list(1.0, 1.0), list(1.0, 2.0), list(1.0, 3.0)), null);
    let fit = ll.lstsq(fit_a, ll.array(list(6.0, 9.0, 12.0), null)).unwrap();
    check_close("lstsq intercept", fit["x"].data[0], 3.0);
    check_close("lstsq slope", fit["x"].data[1], 3.0);
    check_eq("lstsq rank", fit["rank"], "2");
    check_close("solve_triangular", ll.get1(ll.solve_triangular(ll.array(list(list(2.0, 0.0), list(1.0, 3.0)), null), ll.array(list(4.0, 7.0), null), true), 1), 1.6666666666666667);
    check_close("hilbert 1,1", ll.get2(ll.hilbert(3), 1, 1), 0.3333333333333333);
    check_eq("vander", string(ll.vander(ll.array(list(2.0, 3.0), null), 3).to_list()), "[[4.0, 2.0, 1.0], [9.0, 3.0, 1.0]]");
    check_eq("eigvals", ll.eigvals(sym).unwrap().str(), "[1.0, 3.0]");
}

fn test_stats() {
    println("[stats]");
    let a = ll.arange(1.0, 11.0, 1.0);
    check_close("sum", ll.sum(a, null), 55.0);
    check_close("mean", ll.mean(a, null), 5.5);
    check_close("var pop", ll.var(a, 0), 8.25);
    check_close("var sample", ll.var(a, 1), 9.166666666666666);
    check_close("median", ll.median(a), 5.5);
    check_close("q25", ll.percentile(a, 25.0), 3.25);
    check_close("min", ll.min(a, null), 1.0);
    check_close("max", ll.max(a, null), 10.0);
    check_eq("argmin", ll.argmin(ll.array(list(4.0, 1.0, 2.0), null)), "1");
    check_eq("mode", ll.mode(ll.array(list(3, 1, 3, 2), null)).unwrap(), "3");
    let x = ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null);
    let y = ll.array(list(2.0, 4.0, 6.0, 8.0, 10.0), null);
    check_close("corr exact", ll.corrcoef(x, y).at(list(0, 1)), 1.0);
    check_close("cov slope", ll.cov(x, y).at(list(0, 1)), 5.0);
    check_eq("cumsum", ll.cumsum(ll.array(list(1.0, 2.0, 3.0), null)).str(), "[1.0, 3.0, 6.0]");
    check_eq("diff", ll.diff(ll.array(list(1.0, 4.0, 9.0), null)).str(), "[3.0, 5.0]");
    check_eq("bincount", ll.bincount(ll.array(list(0, 1, 1), null), 0).str(), "[1, 2]");
    let h = ll.hist(ll.array(list(0.5, 1.5, 2.5, 3.5), null), 2);
    check_eq("hist counts", h.unwrap()["counts"].str(), "[2, 2]");
    check_eq("col mean", ll.mean(ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null), 0).str(), "[2.0, 3.0]");
    check_close("skew symmetric", ll.skewness(ll.array(list(1.0, 2.0, 3.0), null)), 0.0);
    let z = ll.zscore(a);
    check_close("zscore mean 0", ll.mean(z, null), 0.0);
    check_close("zscore std 1", ll.std(z, 0), 1.0);
    check_close("ema seed", ll.get1(ll.ema(ll.array(list(1.0, 1.0, 1.0), null), 0.5), 2), 1.0);
    check_close("moving_avg", ll.get1(ll.moving_average(ll.array(list(1.0, 2.0, 3.0), null), 3), 0), 2.0);
}

fn test_rand() {
    println("[rand]");
    rnd.set_seed(42);
    let r1 = rnd.rand();
    rnd.set_seed(42);
    check_eq("reproducible", string(rnd.rand()), string(r1));
    check_eq("rand range", string(r1 >= 0.0 and r1 < 1.0), "true");
    let dice = rnd.randint(1, 6);
    check_eq("randint range", string(dice >= 1 and dice <= 6), "true");
    let perm = rnd.permutation(5);
    let sorted_perm = manip.sort(perm, false);
    check_eq("permutation content", sorted_perm.str(), "[0, 1, 2, 3, 4]");
    let xs = list(1, 2, 3, 4, 5);
    rnd.shuffle(xs);
    check_eq("shuffle length", len(xs), "5");
    let bern = rnd.bernoulli_array(list(1000), 0.5);
    let bm = stats.mean(bern, null);
    check_eq("bernoulli mean ~0.5", string(bm > 0.4 and bm < 0.6), "true");
    let na = rnd.normal_dist_array(list(2000), 5.0, 1.0);
    let nm = stats.mean(na, null);
    check_eq("normal mean ~5", string(nm > 4.8 and nm < 5.2), "true");
    let st = rnd.get_state();
    let after = rnd.rand();
    rnd.set_state(st);
    check_eq("state restore", string(rnd.rand()), string(after));
}

fn test_numerics() {
    println("[numerics]");
    let delta_mag = ll.fft_mag(ll.fft(ll.array(list(1.0, 0.0, 0.0, 0.0), null)));
    check_eq("fft delta flat spectrum", delta_mag.str(), "[1.0, 1.0, 1.0, 1.0]");
    let sig = list();
    let i = 0;
    while i < 16 {
        sig.push(sin(6.283185307179586 * 2.0 * float(i) / 16.0));
        i += 1;
    }
    let arr = ll.array(sig, null);
    check_eq("fft sine peak bin", ll.argmax(ll.fft_mag(ll.fft(arr))), "2");
    check_eq("fft roundtrip", ll.allclose(arr, re_of(ll.ifft(ll.fft(arr)))), "true");
    let xs = ll.linspace(0.0, ll.PI, 2001, true);
    let ys = ll.sin(xs);
    check_close("trapz sin", ll.trapz(ys, xs), 2.0);
    check_close("simpson sin", ll.simpson(ll.sin(ll.linspace(0.0, ll.PI, 101, true)), ll.linspace(0.0, ll.PI, 101, true)), 2.0);
    check_close("bisect", num.bisect(fn(v) { return v * v - 4.0; }, 0.0, 5.0), 2.0);
    check_close("newton", num.newton(fn(v) { return v * v - 2.0; }, 1.0), 1.4142135623730951);
    check_close("rk4 exp", num.rk4(fn(t, y) { return y; }, 0.0, 1.0, 1.0, 200).unwrap()["y"].data[200], 2.718281828459045);
    check_close("interp mid", ll.get1(ll.interp(ll.array(list(1.5), null), ll.array(list(0.0, 1.0, 2.0), null), ll.array(list(0.0, 10.0, 20.0), null)), 0), 15.0);
    check_eq("interp clamp", ll.get1(ll.interp(ll.array(list(-5.0), null), ll.array(list(0.0, 1.0), null), ll.array(list(7.0, 9.0), null)), 0), "7.0");
    let coeffs = ll.array(list(1.0, -3.0, 2.0), null);
    check_eq("polyval", ll.polyval(coeffs, 3.0), "2.0");
    check_eq("polyder", ll.polyder(coeffs).str(), "[2.0, -3.0]");
    check_eq("polyint", ll.polyint(coeffs, 0.0).str(), "[0.3333, -1.5, 2.0, 0.0]");
    check_eq("polyroots", ll.polyroots(coeffs).str(), "[2.0, 1.0]");
    let fitted = ll.polyfit(ll.array(list(0.0, 1.0, 2.0), null), ll.array(list(1.0, 3.0, 5.0), null), 1);
    check_close("polyfit slope", ll.get1(fitted, 0), 2.0);
    check_close("polyfit intercept", ll.get1(fitted, 1), 1.0);
    check_eq("next_pow2", num.next_pow2(100), "128");
    check_eq("convolve", ll.convolve_fft(ll.array(list(1.0, 2.0, 3.0), null), ll.array(list(1.0, 1.0), null)).str(), "[1.0, 3.0, 5.0, 3.0]");
    check_eq("isclose true", num.isclose(1.0, 1.0000001), "true");
    check_eq("isclose false", num.isclose(1.0, 1.5), "false");
    check_eq("allclose", ll.allclose(ll.ones(list(3)), ll.ones(list(3))), "true");
}

// Extract the real column of an (n, 2) complex array as a 1-D array.
fn re_of(c) {
    let out = list();
    let i = 0;
    while i < c.shape[0] {
        out.push(c.data[i * 2]);
        i += 1;
    }
    return ll.array(out, null);
}

fn test_format() {
    println("[format]");
    check_eq("fmt_float", fmt.fmt_float(2.5, 2), "2.50");
    check_eq("fmt_float round", fmt.fmt_float(0.99995, 3), "1.000");
    check_eq("fmt_float neg", fmt.fmt_float(-0.5, 1), "-0.5");
    check_eq("fmt_float nan", fmt.fmt_float(nan(), 2), "nan");
    check_eq("g6 trim", fmt.g6(3.0), "3.0");
    check_eq("g6 value", fmt.g6(2.5), "2.5");
    check_eq("fmt_val int", fmt.fmt_val(42), "42");
    check_eq("fmt_val bool", fmt.fmt_val(true), "true");
    check_eq("pad_l", "[" + fmt.pad_l("7", 3) + "]", "[  7]");
    check_eq("rep", fmt.rep("ab", 2), "abab");
    let t = fmt.table_str(list("a", "b"), list(list(1, "x")));
    check_eq("table header", t.slice(0, 5), "a | b");
}

fn test_dataframe() {
    println("[dataframe]");
    let d = ll.dataframe(map(
        "name", list("alice", "bob", "carol"),
        "age", list(30, 25, 41),
        "score", list(91.5, 88.0, 77.25)
    ));
    check_eq("df shape", string(d.shape()), "[3, 3]");
    check_eq("df col mean", string(d.col("age").mean()), "32.0");
    check_eq("df at", d.at(1, "name"), "bob");
    let sorted_d = d.sort_values("age", true);
    check_eq("df sort", sorted_d.at(0, "name"), "carol");
    let filtered = d.filter_rows(fn(r) { return r["age"] > 26; });
    check_eq("df filter rows", filtered.row_count(), "2");
    let g = d.groupby("age", map("n", fn(rows) { return len(rows); }));
    check_eq("df groupby rows", g.row_count(), "3");
    let vc = d.value_counts("age");
    check_eq("df value_counts rows", vc.row_count(), "3");
    let d2 = ll.dataframe(map("name", list("alice", "erin"), "dept", list("eng", "hr")));
    let joined = d.join(d2, "name", "left");
    check_eq("df join rows", joined.row_count(), "3");
    check_eq("df join null fill", string(joined.at(1, "dept")), "null");
    let inner = d.join(d2, "name", "inner");
    check_eq("df inner join rows", inner.row_count(), "1");
    check_eq("df concat_rows", d.concat_rows(d.head(1)).row_count(), "4");
    check_eq("df select_cols", d.select_cols(list("name")).col_count(), "1");
    check_eq("df drop_col", d.head(1).drop_col("score").col_count(), "2");
    check_eq("df has_col", string(d.has_col("age")) + "," + string(d.has_col("zzz")), "true,false");
    let dnull = ll.dataframe(map("x", list(1.0, null, 3.0)));
    check_eq("df drop_na", dnull.drop_na(null).row_count(), "2");
    check_eq("df fill_na", dnull.fill_na(0, null).col("x").to_list(), "[1.0, 0, 3.0]");
    check_eq("df is_na", dnull.is_na().col("x").to_list(), "[false, true, false]");
    check_eq("series unique", ll.series("v", list(1, 1, 2)).unique(), "[1, 2]");
    let ser = ll.series("v", list(5, 3, 9));
    check_eq("series sorted", ser.sorted_by_value(false).to_list(), "[3, 5, 9]");
    check_eq("series map", ser.map(fn(v) { return v * 2; }).to_list(), "[10, 6, 18]");
    check_eq("series filter", ser.filter(fn(v) { return v > 4; }).to_list(), "[5, 9]");
    check_eq("series min/max", string(ser.min()) + "," + string(ser.max()), "3.0,9.0");
    check_eq("series head", ser.head(2).to_list(), "[5, 3]");
    // csv roundtrip via temp file
    let w = d.head(2).to_csv("selftest_tmp.csv");
    check_eq("df csv write", w.is_ok(), "true");
    let back = ll.read_csv_df("selftest_tmp.csv");
    check_eq("df csv read rows", back.unwrap().row_count(), "2");
    check_eq("df csv types", back.unwrap().col("age").dtype, "int");
    let j = d.head(1).to_json("selftest_tmp.json");
    check_eq("df json write", j.is_ok(), "true");
    let jback = ll.read_json_df("selftest_tmp.json");
    check_eq("df json read shape", string(jback.unwrap().shape()), "[1, 3]");
    check_eq("json_stringify", ll.json_stringify(map("a", list(1, 2.5, "x", true, null))), "{\"a\":[1,2.5,\"x\",true,null]}");
    // csv options
    let qf = ll.dataframe(map("a", list("x,y", "say \"hi\""), "b", list(1.5, null)));
    qf.to_csv("selftest_tmp.csv", true);
    let qb = ll.read_csv_df("selftest_tmp.csv").unwrap();
    check_eq("csv quoted roundtrip", qb.at(0, "a"), "x,y");
    check_eq("csv escaped quotes", qb.at(1, "a"), "say \"hi\"");
    check_eq("csv index column", qb.has_col("index"), "true");
    check_eq("csv null roundtrip", string(qb.at(1, "b")), "null");
    let qn = ll.read_csv_df("selftest_tmp.csv", ",", true, null, null, 0, 1).unwrap();
    check_eq("csv nrows", qn.row_count(), "1");
    let qs = ll.read_csv_df("selftest_tmp.csv", ",", true, "string").unwrap();
    check_eq("csv dtype string", type_of(qs.at(0, "b")), "string");
    let qna = ll.read_csv_df("selftest_tmp.csv", ",", true, null, list("x,y")).unwrap();
    check_eq("csv na_values", string(qna.at(0, "a")), "null");
    // reshape: wide <-> long
    let wide2 = ll.dataframe(map("city", list("x", "y"), "jan", list(1.0, 2.0), "feb", list(3.0, 4.0)));
    let lng = wide2.melt(list("city"));
    check_eq("melt shape", string(lng.shape()), "[4, 3]");
    check_eq("melt cols", string(lng.col_names), "[city, variable, value]");
    check_eq("melt first row", string(lng.row_values()[0]), "[x, jan, 1.0]");
    let wide3 = lng.unstack("city", "variable", "value").unwrap();
    check_eq("unstack shape", string(wide3.shape()), "[2, 3]");
    check_eq("unstack roundtrip", string(wide3.row_values()), "[[x, 1.0, 3.0], [y, 2.0, 4.0]]");
    let stk = wide2.stack();
    check_eq("stack rows", stk.row_count(), "6");
    check_eq("stack roundtrip", string(stk.unstack("index", "variable", "value").unwrap().row_values()), "[[0, x, 1.0, 3.0], [1, y, 2.0, 4.0]]");
    let dupd = ll.dataframe(map("k", list("a", "a"), "v", list("x", "x"), "val", list(1.0, 2.0)));
    check_eq("unstack duplicate err", dupd.unstack("k", "v", "val").is_err(), "true");
    // rolling / expanding / ewm
    let sr = ll.series("v", list(1.0, 2.0, 3.0, 4.0, null));
    check_eq("rolling min_periods", string(sr.rolling(3, "mean", 1).to_list()), "[1.0, 1.5, 2.0, 3.0, 3.5]");
    check_eq("rolling default", string(sr.rolling(3, "mean").to_list()), "[null, null, 2.0, 3.0, null]");
    check_eq("rolling centered", string(sr.rolling(3, "mean", 1, true).to_list()), "[1.5, 2.0, 3.0, 3.5, 4.0]");
    check_close("expanding", sr.expanding("mean", 1).get(3), 2.5);
    check_close("ewm", sr.ewm(2, 1).get(1), 1.6666666666666665);
    check_eq("rolling count", string(sr.rolling(3, "count", 1).to_list()), "[1.0, 2.0, 3.0, 3.0, 2.0]");
    // merge options
    let mlf = ll.dataframe(map("id", list(1, 2, 3), "v", list(10.0, 20.0, 30.0)));
    let mrf = ll.dataframe(map("key", list(1, 3, 4), "v", list(100.0, 300.0, 400.0)));
    let mo = mlf.merge(mrf, null, "outer", "id", "key", null, true);
    check_eq("merge indicator", string(mo.col("_merge").to_list()), "[both, left_only, both, right_only]");
    check_eq("merge suffixes", string(mlf.merge(mrf, null, "inner", "id", "key", list("_l", "_r")).col_names), "[id, v_l, v_r, key]");
    // duplicated / between / factorize / get_dummies / explode
    let dfx = ll.dataframe(map("k", list("a", "b", "a", "c"), "n", list(1.0, 5.0, 3.0, 9.0)));
    check_eq("duplicated", string(dfx.duplicated(list("k")).to_list()), "[false, false, true, false]");
    check_eq("between", string(dfx.between("n", 2.0, 6.0).to_list()), "[false, true, true, false]");
    check_eq("factorize codes", string(dfx.factorize("k").unwrap()["codes"].to_list()), "[0, 1, 0, 2]");
    check_eq("get_dummies cols", string(dfx.get_dummies(list("k")).col_names), "[k=a, k=b, k=c, n]");
    let ex = ll.dataframe(map("id", list(1, 2), "tags", list(list("x", "y"), list("z"))));
    check_eq("explode", string(ex.explode("tags").row_values()), "[[1, x], [1, y], [2, z]]");
    // index verbs and column concatenation
    let ia = ll.dataframe(map("r", list("r1", "r2"), "x", list(1.0, 2.0))).set_index("r");
    let ib = ll.dataframe(map("r", list("r2", "r3"), "y", list(30.0, 20.0))).set_index("r");
    check_eq("concat_cols outer", string(ia.concat_cols(ib).row_values()), "[[1.0, null], [2.0, 30.0], [null, 20.0]]");
    check_eq("concat_cols inner", string(ia.concat_cols(ib, "inner").row_values()), "[[2.0, 30.0]]");
    check_eq("set_index", string(ia.col_names) + string(ia.index), "[x][r1, r2]");
    check_eq("reset_index", string(ia.reset_index().col_names), "[index, x]");
    check_eq("reindex", string(ia.reindex(list("r2", "r1", "r9")).row_values()), "[[2.0], [1.0], [null]]");
    // string accessor
    let stx = ll.series("name", list(" Ann ", "bob", null));
    check_eq("text contains", string(stx.text().contains("bo").to_list()), "[false, true, false]");
    check_eq("text upper", string(stx.text().upper().to_list()), "[ ANN , BOB, null]");
    check_eq("text trim", string(stx.text().trim().to_list()), "[Ann, bob, null]");
    check_eq("text length", string(stx.text().length().to_list()), "[5, 3, null]");
    check_eq("text replace", string(stx.text().replace("o", "0").to_list()), "[ Ann , b0b, null]");
    // select / piecewise / clip with array bounds
    let sel = ll.array(list(1.0, 5.0, 9.0), null);
    let conds = list(ll.less(sel, 3.0), ll.greater(sel, 7.0));
    check_eq("select", string(ll.select(conds, list(ll.full(list(3), -1.0), ll.full(list(3), 1.0)), 0.0).to_list()), "[-1.0, 0.0, 1.0]");
    check_eq("piecewise", string(ll.piecewise(sel, conds, list(fn(v) { return v * 10.0; }, 99.0)).to_list()), "[10.0, 5.0, 99.0]");
    check_eq("clip array bounds", string(ll.clip(sel, ll.full(list(3), 2.0), ll.full(list(3), 6.0)).to_list()), "[2.0, 5.0, 6.0]");
    // histogram2d / weighted bincount
    let h2 = ll.histogram2d(ll.array(list(0.0, 1.0, 1.0, 2.0), null), ll.array(list(0.0, 1.0, 1.0, 2.0), null), 2).unwrap();
    check_eq("histogram2d", string(h2["counts"].to_list()), "[[1, 0], [0, 3]]");
    check_eq("bincount_weighted", ll.bincount_weighted(ll.array(list(0, 1, 1), null), ll.array(list(0.5, 1.0, 2.0), null), 3).str(), "[0.5, 3.0, 0.0]");
    // dtype introspection
    check_close("finfo eps", ll.finfo(null)["eps"], 2.220446049250313e-16);
    check_eq("iinfo max", ll.iinfo(null)["max"], "9223372036854775807");
    check_eq("result_type", ll.result_type(ll.array(list(1, 2), null), ll.array(list(1.0), null)), "float64");
    check_eq("can_cast", string(ll.can_cast(ll.array(list(1, 2), null), "float")), "true");
    // extra samplers: means land where they should
    rnd.set_seed(7);
    let gacc = 0.0;
    let gi = 0;
    while gi < 2000 {
        gacc += ll.gamma(2.0, 1.0);
        gi += 1;
    }
    check_close("gamma mean", gacc / 2000.0, 2.0314239173319644);
    rnd.set_seed(7);
    let cacc = 0.0;
    gi = 0;
    while gi < 2000 {
        cacc += ll.chi2_sample(4.0);
        gi += 1;
    }
    check_close("chi2 mean", cacc / 2000.0, 4.062847834663929);
    // batched matmul / tensordot / einsum
    let bb = ll.ones(list(2, 2, 2));
    check_eq("batched matmul shape", ll.shape_str(ll.matmul(bb, bb).shape), "(2, 2, 2)");
    check_close("batched matmul value", ll.matmul(bb, bb).at(list(0, 0, 0)), 2.0);
    let am = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    let bm = ll.array(list(list(5.0, 6.0), list(7.0, 8.0)), null);
    check_eq("tensordot", string(ll.tensordot(am, bm, 1).to_list()), "[[19.0, 22.0], [43.0, 50.0]]");
    check_close("einsum dot", ll.einsum("i,i->", list(ll.array(list(1.0, 2.0), null), ll.array(list(3.0, 4.0), null))), 11.0);
    check_eq("einsum matmul", string(ll.einsum("ij,jk->ik", list(am, bm)).to_list()), "[[19.0, 22.0], [43.0, 50.0]]");
    check_eq("einsum transpose", string(ll.einsum("ij->ji", list(am)).to_list()), "[[1.0, 3.0], [2.0, 4.0]]");
    // arbitrary-length FFT
    let fx = ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), null);
    let ff = ll.fft_any_len(fx);
    check_eq("fft_any_len rows", ff.shape[0], "6");
    check_close("fft bin0", ll.get2(ff, 0, 0), 21.0);
    check_close("fft bin1 re", ll.get2(ff, 1, 0), -3.0);
    check_close("fft bin1 im", ll.get2(ff, 1, 1), 5.196152422706632);
    check_eq("rfft shape", ll.shape_str(ll.rfft(fx).shape), "(4, 2)");
    check_close("fft2 dc", ll.fft2(ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null)).at(list(0, 0, 0)), 10.0);
    check_eq("fftshift", ll.fftshift(ll.array(list(0.0, 1.0, 2.0, 3.0), null), 0).str(), "[2.0, 3.0, 0.0, 1.0]");
    // groupby depth
    let gdf = ll.dataframe(map("dept", list("eu", "eu", "us", "us", "us"), "rev", list(10.0, 20.0, 30.0, 40.0, 50.0)));
    let ga = gdf.groupby_agg("dept", map("rev", list("mean", "sum", "count"))).unwrap();
    check_eq("groupby_agg cols", string(ga.col_names), "[dept, rev_mean, rev_sum, rev_count]");
    check_eq("groupby_agg rows", string(ga.row_values()), "[[eu, 15.0, 30.0, 2], [us, 40.0, 120.0, 3]]");
    check_eq("transform", string(gdf.transform("dept", "rev", "mean").to_list()), "[15.0, 15.0, 40.0, 40.0, 40.0]");
    // chunked processing
    let cv = ll.arange(0.0, 10.0, 1.0);
    check_eq("chunked_apply", ll.chunked_apply(cv, 4, fn(c) {
        let acc = 0.0;
        let i = 0;
        while i < c.size() {
            acc += c.at(list(i));
            i += 1;
        }
        return acc;
    }).str(), "[6.0, 22.0, 17.0]");
    check_close("chunked_fold", ll.chunked_fold(cv, 3, 0.0, fn(acc, c) {
        let s2 = acc;
        let i = 0;
        while i < c.size() {
            s2 += c.at(list(i));
            i += 1;
        }
        return s2;
    }), 45.0);
    // advanced frame operations
    let wide = ll.dataframe(map(
        "dept", list("eng", "eng", "hr", "hr"),
        "who", list("a", "b", "c", "d"),
        "v", list(1.0, 2.0, 3.0, 4.0)
    ));
    let piv = wide.pivot_table("dept", "who", "v", "mean");
    check_eq("pivot shape", string(piv.shape()), "[2, 5]");
    check_close("pivot cell", piv.at(0, "a"), 1.0);
    check_eq("drop_duplicates", wide.drop_duplicates(list("dept")).row_count(), "2");
    check_eq("nlargest", wide.nlargest("v", 2).at(0, "who"), "d");
    check_eq("nsmallest", wide.nsmallest("v", 2).at(0, "who"), "a");
    check_eq("rolling mean", string(wide.rolling("v", 2, "mean").to_list()), "[null, 1.5, 2.5, 3.5]");
    check_eq("apply_col", string(wide.apply_col("v", fn(x) { return x * 10.0; }).to_list()), "[10.0, 20.0, 30.0, 40.0]");
    check_eq("rank ties", string(ll.series("v", list(30, 10, 10, 20)).rank(false).to_list()), "[4.0, 1.5, 1.5, 3.0]");
    let side = ll.dataframe(map("who", list("a", "c"), "city", list("x", "y")));
    check_eq("merge left rows", wide.merge(side, "who", "left").row_count(), "4");
    check_eq("merge inner rows", wide.merge(side, "who", "inner").row_count(), "2");
    check_eq("to_markdown header", wide.head(1).to_markdown().slice(0, 6), "| dept");
    check_eq("corr diagonal", wide.corr().at(0, "v"), "1.0");
    // describe is self-describing now
    let dd = d.describe();
    check_eq("describe shape", string(dd.shape()), "[8, 3]");
    check_eq("describe label", dd.at(0, "statistic"), "count");
    check_eq("describe label max", dd.at(7, "statistic"), "max");
    check_close("describe mean age", dd.at(1, "age"), 32.0);
    check_eq("info header", d.info().slice(0, 10), "columns: 3");
    // time-series helpers
    let ts = ll.dataframe(map("v", list(10.0, 12.0, 9.0)));
    check_eq("shift", string(ts.shift("v", 1).to_list()), "[null, 10.0, 12.0]");
    check_eq("diff_col", string(ts.diff_col("v", 1).to_list()), "[null, 2.0, -3.0]");
    check_close("pct_change", ts.pct_change("v", 1).get(2), -0.25);
    // multi-key grouping / sorting / binning
    let gg = ll.dataframe(map(
        "a", list("x", "x", "y"),
        "b", list(1, 2, 1),
        "v", list(10.0, 20.0, 30.0)
    ));
    let gm = gg.groupby_multi(list("a", "b"), map("n", fn(rows) { return len(rows); }));
    check_eq("groupby_multi rows", gm.row_count(), "3");
    check_eq("groupby_multi cols", gm.col_count(), "3");
    check_eq("sort_by multi", gg.sort_by(list("a", "v"), false).at(0, "v"), "10.0");
    check_eq("cut", string(gg.cut("v", 2).to_list()), "[0, 1, 1]");
    check_eq("qcut", string(gg.qcut("v", 2).to_list()), "[0, 1, 1]");
    check_eq("sample rows", gg.sample(2, 1, false).unwrap().row_count(), "2");
    let allnull = ll.dataframe(map("x", list(null, null)));
    check_eq("describe all-null", allnull.describe().col_count(), "1");
    let orig = ll.dataframe(map("a", list(1, 2)));
    let dup = orig.copy().set_col("a", list(9, 9));
    check_eq("copy isolation", string(orig.col("a").to_list()), "[1, 2]");
    check_eq("copy edited", string(dup.col("a").to_list()), "[9, 9]");
}

fn test_axis() {
    println("[axis]");
    let m = ll.array(list(list(3.0, 1.0), list(2.0, 4.0)), null);
    check_eq("sort ax0", string(ll.sort(m, false, 0).to_list()), "[[2.0, 1.0], [3.0, 4.0]]");
    check_eq("sort ax1", string(ll.sort(m, false, 1).to_list()), "[[1.0, 3.0], [2.0, 4.0]]");
    check_eq("sort ax-1", string(ll.sort(m, false, -1).to_list()), "[[1.0, 3.0], [2.0, 4.0]]");
    check_eq("sort desc ax1", string(ll.sort(m, true, 1).to_list()), "[[3.0, 1.0], [4.0, 2.0]]");
    check_eq("argsort ax0", string(ll.argsort(m, false, 0).to_list()), "[[1, 0], [0, 1]]");
    check_eq("take ax1", string(ll.take(m, list(1, 0), 1).to_list()), "[[1.0, 3.0], [4.0, 2.0]]");
    check_eq("compress ax1", string(ll.compress(m, ll.array(list(true, false), null), 1).to_list()), "[[3.0], [2.0]]");
    let dup = ll.array(list(list(1.0, 2.0), list(3.0, 4.0), list(1.0, 2.0)), null);
    check_eq("unique rows", string(ll.unique(dup, 0).unwrap().to_list()), "[[1.0, 2.0], [3.0, 4.0]]");
    let v = ll.array(list(1.0, 2.0, 3.0), null);
    check_eq("pad edge", ll.pad(v, 2, 0.0, "edge").str(), "[1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0]");
    check_eq("pad reflect", ll.pad(v, 2, 0.0, "reflect").str(), "[3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]");
    check_eq("pad symmetric", ll.pad(v, 2, 0.0, "symmetric").str(), "[2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 2.0]");
    check_eq("pad wrap", ll.pad(v, 2, 0.0, "wrap").str(), "[2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0]");
    check_eq("pad constant", ll.pad(v, 1, 9.0).str(), "[9.0, 1.0, 2.0, 3.0, 9.0]");
    check_eq("flip ax1", string(ll.flip(m, 1).to_list()), "[[1.0, 3.0], [4.0, 2.0]]");
    check_eq("roll ax1", string(ll.roll(m, 1, 1).to_list()), "[[1.0, 3.0], [4.0, 2.0]]");
    check_eq("repeat ax0", string(ll.repeat(m, 2, 0).to_list()), "[[3.0, 1.0], [3.0, 1.0], [2.0, 4.0], [2.0, 4.0]]");
    let sp = ll.split(m, 2, 1);
    check_eq("split ax1", string(sp[0].to_list()) + string(sp[1].to_list()), "[[3.0], [2.0]][[1.0], [4.0]]");
    let rows = ll.apply_along_axis(m, fn(r) {
        let acc = 0.0;
        let i = 0;
        while i < len(r) {
            acc += r[i];
            i += 1;
        }
        return acc;
    }, 1);
    check_eq("apply rows", rows.str(), "[4.0, 6.0]");
    let cols = ll.apply_along_axis(m, fn(c) {
        let acc = 0.0;
        let i = 0;
        while i < len(c) {
            acc += c[i];
            i += 1;
        }
        return acc;
    }, 0);
    check_eq("apply cols", cols.str(), "[5.0, 5.0]");
    let two = ll.array(list(list(1.0, 2.0), list(10.0, 20.0)), null);
    check_eq("diff ax0", string(ll.diff(two, 1, 0).to_list()), "[[9.0, 18.0]]");
    check_eq("diff ax1", string(ll.diff(two, 1, 1).to_list()), "[[1.0], [10.0]]");
    check_eq("diff n=2", ll.diff(ll.array(list(1.0, 3.0, 6.0, 10.0), null), 2).str(), "[1.0, 1.0]");
    let row3 = ll.array(list(list(1.0, 2.0, 4.0)), null);
    check_eq("gradient ax1", string(ll.gradient(row3, 1).to_list()), "[[1.0, 1.5, 2.0]]");
}

fn test_indexing() {
    println("[indexing]");
    let a = ll.arange(0.0, 12.0, 1.0).reshape(list(3, 4));
    check_eq("slice rows", string(ll.slice(a, list(list(0, 2), null)).to_list()), "[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]");
    check_eq("slice reversed row", string(ll.slice(a, list(1, list(null, null, -1))).to_list()), "[7.0, 6.0, 5.0, 4.0]");
    check_eq("slice step 2", string(ll.slice(a, list(null, list(null, null, 2))).to_list()), "[[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]]");
    check_eq("slice negative bounds", string(ll.slice(a, list(list(-2, null), list(1, 3))).to_list()), "[[5.0, 6.0], [9.0, 10.0]]");
    check_eq("slice empty", ll.slice(a, list(list(5, 9), null)).str(), "[]");
    check_eq("slice 3d mixed", string(ll.slice(ll.arange(0.0, 24.0, 1.0).reshape(list(2, 3, 4)), list(null, 1, list(1, 3))).to_list()), "[[5.0, 6.0], [17.0, 18.0]]");
    check_eq("take_axis rows", string(ll.take_axis(a, list(2, 0), 0).to_list()), "[[8.0, 9.0, 10.0, 11.0], [0.0, 1.0, 2.0, 3.0]]");
    check_eq("select_cols", string(ll.select_cols(a, list(3, 1)).to_list()), "[[3.0, 1.0], [7.0, 5.0], [11.0, 9.0]]");
    let mask = ll.array(list(list(true, false, true, false), list(false, false, true, true), list(true, true, false, false)), null);
    check_eq("boolean_index", ll.boolean_index(a, mask).str(), "[0.0, 2.0, 6.0, 7.0, 8.0, 9.0]");
    check_eq("masked_fill", string(ll.masked_fill(a, mask, -1.0).to_list()), "[[-1.0, 1.0, -1.0, 3.0], [4.0, 5.0, -1.0, -1.0], [-1.0, -1.0, 10.0, 11.0]]");
    check_eq("mask_count", ll.mask_count(mask), "6");
    check_eq("diagonal", ll.diagonal(a, 0).str(), "[0.0, 5.0, 10.0]");
    check_eq("diagonal offset", ll.diagonal(a, 1).str(), "[1.0, 6.0, 11.0]");
    check_eq("diagonal below", ll.diagonal(a, -2).str(), "[8.0]");
    check_eq("broadcast_to", string(ll.broadcast_to(ll.array(list(1.0, 2.0), null), list(2, 2)).to_list()), "[[1.0, 2.0], [1.0, 2.0]]");
    check_eq("ravel_multi_index", ll.ravel_multi_index(list(2, 3), list(3, 4)), "11");
    check_eq("unravel_index", string(ll.unravel_index(11, list(3, 4))), "[2, 3]");
    let b = ll.zeros(list(2, 3));
    ll.set_slice(b, list(0, list(1, 3)), 9.0);
    check_eq("set_slice", string(b.to_list()), "[[0.0, 9.0, 9.0], [0.0, 0.0, 0.0]]");
    check_eq("compress_axis", string(ll.compress_axis(a, ll.array(list(true, false, true), null), 0).to_list()), "[[0.0, 1.0, 2.0, 3.0], [8.0, 9.0, 10.0, 11.0]]");
    check_eq("gather", ll.gather(a, list(0, 5, 11)).str(), "[0.0, 5.0, 11.0]");
    check_eq("at_least_2d", string(ll.at_least_2d(ll.array(list(1, 2, 3), null)).to_list()), "[[1, 2, 3]]");
    check_eq("slice_rows", string(ll.slice_rows(a, 1, 3).to_list()), "[[4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]]");
}

fn test_reduce() {
    println("[reduce]");
    let c = ll.arange(0.0, 24.0, 1.0).reshape(list(2, 3, 4));
    check_close("sum all", ll.sum(c, null), 276.0);
    check_eq("sum axis0", string(ll.sum(c, 0).to_list()), "[[12.0, 14.0, 16.0, 18.0], [20.0, 22.0, 24.0, 26.0], [28.0, 30.0, 32.0, 34.0]]");
    check_eq("sum axis1", string(ll.sum(c, 1).to_list()), "[[12.0, 15.0, 18.0, 21.0], [48.0, 51.0, 54.0, 57.0]]");
    check_eq("sum axis2", string(ll.sum(c, 2).to_list()), "[[6.0, 22.0, 38.0], [54.0, 70.0, 86.0]]");
    check_eq("sum keepdims shape", ll.shape_str(ll.sum(c, 2, true).shape), "(2, 3, 1)");
    check_eq("mean axis1", string(ll.mean(c, 1).to_list()), "[[4.0, 5.0, 6.0, 7.0], [16.0, 17.0, 18.0, 19.0]]");
    check_eq("min axis2", string(ll.min(c, 2).to_list()), "[[0.0, 4.0, 8.0], [12.0, 16.0, 20.0]]");
    check_eq("max axis0", string(ll.max(c, 0).to_list()), "[[12.0, 13.0, 14.0, 15.0], [16.0, 17.0, 18.0, 19.0], [20.0, 21.0, 22.0, 23.0]]");
    check_eq("argmax axis1", string(ll.argmax(c, 1).to_list()), "[[2, 2, 2, 2], [2, 2, 2, 2]]");
    check_eq("argmin axis0", string(ll.argmin(ll.array(list(list(3.0, 1.0), list(2.0, 5.0)), null), 0).to_list()), "[1, 0]");
    check_close("std axis2", ll.get2(ll.std(c, 0, 2), 0, 0), 1.118033988749895);
    check_eq("median axis2", string(ll.median(c, 2).to_list()), "[[1.5, 5.5, 9.5], [13.5, 17.5, 21.5]]");
    check_eq("cumsum axis1", string(ll.cumsum(c, 1).to_list()), "[[[0.0, 1.0, 2.0, 3.0], [4.0, 6.0, 8.0, 10.0], [12.0, 15.0, 18.0, 21.0]], [[12.0, 13.0, 14.0, 15.0], [28.0, 30.0, 32.0, 34.0], [48.0, 51.0, 54.0, 57.0]]]");
    check_eq("cumprod axis0", string(ll.cumprod(ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null), 0).to_list()), "[[1.0, 2.0], [3.0, 8.0]]");
    let m = ll.array(list(list(true, false), list(true, true)), null);
    check_eq("any axis0", string(ll.any_axis(m, 0).to_list()), "[true, true]");
    check_eq("all axis1", string(ll.all_axis(m, 1).to_list()), "[false, true]");
    check_eq("ptp axis1", string(ll.ptp(c, 1).to_list()), "[[8.0, 8.0, 8.0, 8.0], [8.0, 8.0, 8.0, 8.0]]");
    check_close("negative axis", ll.get2(ll.sum(c, -1), 1, 0), 54.0);
    check_close("1d axis -> scalar", ll.sum(ll.array(list(1.0, 2.0, 3.0), null), 0), 6.0);
}

fn test_signal() {
    println("[signal]");
    let a = ll.array(list(1.0, 2.0, 3.0), null);
    let k = ll.array(list(1.0, 1.0), null);
    check_eq("convolution full", ll.convolution(a, k, null).str(), "[1.0, 3.0, 5.0, 3.0]");
    check_eq("convolution same", ll.convolution(a, k, "same").str(), "[1.0, 3.0, 5.0]");
    check_eq("convolution valid", ll.convolution(a, k, "valid").str(), "[3.0, 5.0]");
    check_eq("correlate", ll.correlate(a, ll.array(list(1.0, 2.0), null), "valid").str(), "[5.0, 8.0]");
    check_eq("hann", ll.hann(5).str(), "[0.0, 0.5, 1.0, 0.5, 0.0]");
    check_eq("hamming", ll.hamming(5).str(), "[0.08, 0.54, 1.0, 0.54, 0.08]");
    check_eq("bartlett", ll.bartlett(5).str(), "[0.0, 0.5, 1.0, 0.5, 0.0]");
    check_close("blackman centre", ll.get1(ll.blackman(5), 2), 1.0);
    check_eq("kaiser centre", ll.get1(ll.kaiser(5, 8.6), 2), "1.0");
    check_close("bessel_i0(1)", ll.bessel_i0(1.0), 1.2660658777520082);
    let noisy = ll.array(list(1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0), null);
    check_eq("moving_median", ll.moving_median(noisy, 3).str(), "[2.0, 2.0, 5.0, 3.0, 8.0, 4.0, 6.5]");
    check_eq("detrend", ll.detrend(ll.array(list(1.0, 3.0, 5.0, 7.0), null)).str(), "[0.0, 0.0, 0.0, 0.0]");
    let pk = ll.find_peaks(noisy, null, 1).unwrap();
    check_eq("find_peaks indices", pk["indices"].str(), "[1, 3, 5]");
    check_eq("find_peaks heights", pk["heights"].str(), "[5.0, 8.0, 9.0]");
    check_eq("zero_crossings", ll.zero_crossings(ll.array(list(1.0, -1.0, -2.0, 3.0), null)), "2");
    check_eq("resample_linear", ll.resample_linear(ll.array(list(0.0, 10.0), null), 3).str(), "[0.0, 5.0, 10.0]");
    check_eq("fft_freq", ll.fft_freq(4, 1.0).str(), "[0.0, 0.25, -0.5, -0.25]");
    check_close("rms", ll.rms(ll.array(list(3.0, 4.0), null)), 3.5355339059327378);
    check_eq("window dispatch", ll.window("hann", 3).str(), "[0.0, 1.0, 0.0]");
}

fn test_optimize() {
    println("[optimize]");
    let g = ll.golden_section(fn(v) { return (v - 2.0) * (v - 2.0) + 1.0; }, -5.0, 5.0, 1.0e-10, 200).unwrap();
    check_close("golden_section x", g["x"][0], 2.0);
    check_close("golden_section fx", g["fx"], 1.0);
    check_eq("golden_section converged", g["converged"], "true");
    let f2 = fn(v) { return (v[0] - 3.0) * (v[0] - 3.0) + (v[1] + 1.0) * (v[1] + 1.0); };
    let nm = ll.nelder_mead(f2, list(0.0, 0.0), 1.0e-10, 1000).unwrap();
    check_close("nelder_mead x0", nm["x"][0], 3.0);
    check_close("nelder_mead x1", nm["x"][1], -1.0);
    check_eq("nelder_mead converged", nm["converged"], "true");
    let gr = fn(v) { return list(2.0 * (v[0] - 3.0), 2.0 * (v[1] + 1.0)); };
    let gd = ll.gradient_descent(f2, gr, list(0.0, 0.0), 0.1, 2000, 1.0e-9, 0.0).unwrap();
    check_close("gradient_descent x0", gd["x"][0], 3.0);
    let ad = ll.adam(f2, gr, list(0.0, 0.0), 0.1, 2000, 1.0e-9).unwrap();
    check_close("adam x1", ad["x"][1], -1.0);
    let ng = ll.numerical_gradient(f2, list(1.0, 1.0), 1.0e-5);
    check_close("numerical_gradient 0", ll.get1(ng, 0), -4.0);
    check_close("numerical_gradient 1", ll.get1(ng, 1), 4.0);
    let ls = ll.line_search_armijo(f2, list(0.0, 0.0), list(1.0, 1.0), list(-6.0, 4.0), 1.0, 1.0e-4);
    check_eq("armijo accepts full step", ls, "1.0");
}

fn test_distributions() {
    println("[distributions]");
    check_close("erf(1)", ll.erf(1.0), 0.8427007929497149);
    check_eq("norm_cdf(0)", ll.norm_cdf(0.0), "0.5");
    check_close("norm_cdf(1.96)", ll.norm_cdf(1.959963985), 0.975);
    check_close("norm_ppf(0.975)", ll.norm_ppf(0.975), 1.9599639845400545);
    check_eq("norm_ppf(0.5)", ll.norm_ppf(0.5), "0.0");
    check_close("lgamma(0.5)", ll.lgamma(0.5), 0.5723649429247001);
    check_close("gamma(5)", ll.gamma_fn(5.0), 24.0);
    check_close("betai(2,3,.5)", ll.betai(2.0, 3.0, 0.5), 0.6875);
    check_close("gammainc(2,2)", ll.gammainc(2.0, 2.0), 0.5939941502901618);
    check_close("t_cdf(2.228,10)", ll.t_cdf(2.228138852, 10.0), 0.975);
    check_close("t_ppf(.975,10)", ll.t_ppf(0.975, 10.0), 2.228138852);
    check_close("chi2_cdf(5.991,2)", ll.chi2_cdf(5.991464547, 2.0), 0.95);
    check_close("chi2_ppf(.95,2)", ll.chi2_ppf(0.95, 2.0), 5.991464547);
    check_close("f_cdf(4.1028,2,10)", ll.f_cdf(4.102821, 2.0, 10.0), 0.95);
    check_close("p_t(2.228,10)", ll.p_t(2.228138852, 10.0), 0.05);
    check_close("p_corr(.5,20)", ll.p_corr(0.5, 20), 0.024769558804109693);
    check_close("binom_cdf(3,10,.5)", ll.binom_cdf(3, 10, 0.5), 0.171875);
    check_close("poisson_cdf(3,2)", ll.poisson_cdf(3, 2.0), 0.8571234605);
    check_close("t_interval_half", ll.t_interval_half(1.0, 10.0, 0.95), 2.228138852);
    check_close("z_interval_half", ll.z_interval_half(1.0, 0.95), 1.959963985);
}

fn test_ml() {
    println("[ml]");
    // exact linear relationship: y = 3 + 2 x1 - x2
    let X = ll.array(list(
        list(1.0, 0.0), list(2.0, 1.0), list(3.0, 0.5),
        list(4.0, 2.0), list(5.0, 1.5), list(6.0, 0.0)
    ), null);
    let y = ll.array(list(5.0, 6.0, 8.5, 9.0, 11.5, 15.0), null);
    let m = ll.ols(X, y, true).unwrap();
    check_close("ols intercept", m["intercept"], 3.0);
    check_close("ols coef0", ll.get1(m["coef"], 0), 2.0);
    check_close("ols coef1", ll.get1(m["coef"], 1), -1.0);
    check_close("ols r2", m["r2"], 1.0);
    check_eq("ols df", m["df_resid"], "3");
    check_eq("ols params len", m["params"].size(), "3");

    // split: deterministic for a fixed seed
    let s1 = ll.train_test_split(X, y, 0.33, 7, true).unwrap();
    let s2 = ll.train_test_split(X, y, 0.33, 7, true).unwrap();
    check_eq("split train rows", s1["X_train"].shape[0], "4");
    check_eq("split test rows", s1["X_test"].shape[0], "2");
    check_eq("split deterministic", ll.allclose(s1["y_test"], s2["y_test"]), "true");

    // scaling
    let sc = ll.standardize(X).unwrap();
    check_close("standardize mean", ll.get1(ll.mean(sc["X"], 0), 0), 0.0);
    check_close("standardize std", ll.get1(ll.std(sc["X"], 0, 0), 0), 1.0);
    let mm = ll.minmax_scale(X).unwrap();
    check_close("minmax lo", ll.get1(ll.min(mm["X"], 0), 0), 0.0);
    check_close("minmax hi", ll.get1(ll.max(mm["X"], 0), 0), 1.0);

    // PCA on strongly correlated data
    let P = ll.array(list(
        list(1.0, 1.1), list(2.0, 2.2), list(3.0, 2.9),
        list(4.0, 4.2), list(5.0, 4.9), list(6.0, 6.1)
    ), null);
    let p = ll.pca(P, 1).unwrap();
    check_eq("pca n_components", p["n_components"], "1");
    check_eq("pca transformed shape", ll.shape_str(p["transformed"].shape), "(6, 1)");
    check_eq("pca ratio > 0.99", string(ll.get1(p["explained_ratio"], 0) > 0.99), "true");

    // k-means on three well-separated blobs
    let B = ll.array(list(
        list(0.0, 0.0), list(0.1, 0.2), list(-0.1, 0.1),
        list(5.0, 5.0), list(5.2, 4.9), list(4.9, 5.1),
        list(10.0, 0.0), list(10.1, 0.2), list(9.9, -0.1)
    ), null);
    let km = ll.kmeans(B, 3, 100, 42, 1.0e-8).unwrap();
    let lab = km["labels"];
    check_eq("kmeans first blob", string(lab.data[0]) + string(lab.data[1]) + string(lab.data[2]), string(lab.data[0]) + string(lab.data[0]) + string(lab.data[0]));
    check_eq("kmeans distinct", string(lab.data[0] != lab.data[3]) + string(lab.data[3] != lab.data[6]), "truetrue");
    check_eq("kmeans centroids shape", ll.shape_str(km["centroids"].shape), "(3, 2)");
    check_eq("kmeans inertia small", string(km["inertia"] < 1.0), "true");

    // metrics
    let yt = ll.array(list(1.0, 2.0, 3.0), null);
    let yp = ll.array(list(1.0, 2.0, 4.0), null);
    check_close("mse", ll.mse(yt, yp), 0.3333333333333333);
    check_close("rmse", ll.rmse(yt, yp), 0.5773502691896257);
    check_close("mae", ll.mae(yt, yp), 0.3333333333333333);
    check_close("mape", ll.mape(yt, yp), 100.0 / 9.0);
    let ct = ll.array(list(0, 1, 1, 0, 1), null);
    let cp = ll.array(list(0, 1, 0, 0, 1), null);
    check_close("accuracy", ll.accuracy(ct, cp), 0.8);
    check_eq("confusion", string(ll.confusion_matrix(ct, cp, 2).unwrap().to_list()), "[[2, 0], [1, 2]]");
    let rep = ll.classification_report(ct, cp, 2).unwrap();
    check_close("precision0", ll.get1(rep["precision"], 0), 0.6666666666666666);
    check_close("recall1", ll.get1(rep["recall"], 1), 0.6666666666666666);
    check_close("macro f1", rep["macro_f1"], 0.8);

    // activations & encoding
    check_close("sigmoid(0)", ll.get1(ll.sigmoid(ll.array(list(0.0), null)), 0), 0.5);
    check_eq("softmax uniform", string(ll.softmax(ll.array(list(0.0, 0.0), null)).unwrap().to_list()), "[0.5, 0.5]");
    check_close("logsumexp", ll.logsumexp(ll.array(list(0.0, 0.0), null)), 0.6931471805599453);
    check_eq("one_hot", string(ll.one_hot(ll.array(list(0, 2, 1), null), 3).unwrap().to_list()), "[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]");
    // ridge at alpha = 0 reproduces OLS
    let r0 = ll.ridge(X, y, 0.0, true).unwrap();
    check_close("ridge alpha0 coef0", ll.get1(r0["coef"], 0), 2.0);

    // logistic regression on a monotone pattern
    let LX = ll.array(list(
        list(-3.0), list(-2.0), list(-1.5), list(-1.0), list(-0.5),
        list(0.5), list(1.0), list(1.5), list(2.0), list(3.0)
    ), null);
    let Ly = ll.array(list(0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0), null);
    let lg = ll.logistic(LX, Ly, true).unwrap();
    check_close("logistic coef", ll.get1(lg["coef"], 0), 1.0842141992165693);
    check_close("logistic se", ll.get1(lg["se"], 1), 0.6332321606559633);
    check_eq("logistic converged", lg["converged"], "true");
    check_close("logistic pseudo r2", lg["pseudo_r2"], 0.37685653093063964);

    // weighted least squares downweights an outlier
    let wX = ll.array(list(list(1.0), list(2.0), list(3.0), list(4.0), list(5.0)), null);
    let wy = ll.array(list(2.0, 4.0, 6.0, 8.0, 100.0), null);
    let ww = ll.array(list(1.0, 1.0, 1.0, 1.0, 0.01), null);
    let wf = ll.wls(wX, wy, ww, true).unwrap();
    check_eq("wls slope near truth", string(ll.get1(wf["coef"], 0) < 3.0), "true");
}

fn test_nn() {
    println("[nn]");
    // initialisers
    let w = nn.init_xavier_uniform(list(2, 3), 1);
    check_eq("nn xavier shape", ll.shape_str(w.shape), "(2, 3)");
    check_eq("nn xavier dtype", w.dtype, "float");
    let h = nn.init_he_normal(list(4, 2), 7);
    check_eq("nn he shape", ll.shape_str(h.shape), "(4, 2)");
    let o = nn.init_orthogonal(list(3, 3), 1.0, 5);
    let prod = ll.matmul(o, o.transpose());
    check_close("nn orthogonal diag", ll.get2(prod, 0, 0), 1.0);
    check_close("nn orthogonal offdiag", ll.get2(prod, 0, 1), 0.0);

    // Dense analytic forward/backward
    let d = new Dense(2, 1, 0);
    d.W = ll.array(list(list(1.0), list(2.0)), null);
    d.b = ll.array(list(list(0.0)), null);
    let xin = ll.array(list(list(1.0, 2.0)), null);
    let yf = d.forward(xin);
    check_close("nn dense fwd", ll.get2(yf, 0, 0), 5.0);
    let dx = d.backward(ll.array(list(list(1.0)), null));
    check_close("nn dense dW0", ll.get2(d.dW, 0, 0), 1.0);
    check_close("nn dense dW1", ll.get2(d.dW, 1, 0), 2.0);
    check_close("nn dense db", ll.get2(d.db, 0, 0), 1.0);
    check_close("nn dense dX", ll.get2(dx, 0, 1), 2.0);

    // losses
    let m = nn.loss_mse(ll.array(list(1.0, 2.0), null), ll.array(list(1.0, 4.0), null));
    check_close("nn mse loss", m["loss"], 2.0);
    check_close("nn mse grad", ll.get1(m["grad"], 1), 2.0);
    let logits = ll.array(list(list(1.0, 2.0, 3.0), list(0.0, 0.0, 0.0)), null);
    let ce = nn.loss_cross_entropy(ll.array(list(2, 0), null), logits);
    check_close("nn cross entropy", ce["loss"], 0.7531091265539935);
    let bz = nn.loss_bce_logits(ll.array(list(1.0, 0.0), null), ll.array(list(0.5, -0.5), null));
    check_close("nn bce logits", bz["loss"], 0.4740769841801067);
    let hg = nn.loss_hinge(ll.array(list(1.0, -1.0), null), ll.array(list(0.5, 0.5), null));
    check_close("nn hinge", hg["loss"], 1.0);
    let kl = nn.loss_kl(ll.array(list(0.5, 0.5), null), ll.array(list(0.25, 0.75), null));
    check_close("nn kl", kl["loss"], 0.14384103622589042);

    // activations
    let rl = new ReLU();
    let rf = rl.forward(ll.array(list(list(-1.0, 2.0)), null));
    check_close("nn relu fwd", ll.get2(rf, 0, 1), 2.0);
    let rb = rl.backward(ll.ones(list(1, 2)));
    check_close("nn relu bwd", ll.get2(rb, 0, 0), 0.0);
    let sg = new Sigmoid();
    let sf = sg.forward(ll.array(list(list(0.0)), null));
    check_close("nn sigmoid fwd", ll.get2(sf, 0, 0), 0.5);
    check_close("nn sigmoid bwd", ll.get2(sg.backward(ll.ones(list(1, 1))), 0, 0), 0.25);
    let sm = new Softmax();
    sm.forward(ll.array(list(list(0.0, 0.0)), null));
    let smb = sm.backward(ll.array(list(list(1.0, 0.0)), null));
    check_close("nn softmax bwd0", ll.get2(smb, 0, 0), 0.25);
    check_close("nn softmax bwd1", ll.get2(smb, 0, 1), -0.25);

    // normalisation layers
    let bx = ll.array(list(list(1.0, 2.0), list(3.0, 6.0), list(5.0, 10.0)), null);
    let bn = new BatchNorm(2);
    let bo = bn.forward(bx);
    check_close("nn bn col mean", ll.get1(ll.mean(bo, 0), 0), 0.0);
    check_eq("nn bn col var", string(ll.get1(ll.var(bo, 0, 0), 0) > 0.999), "true");
    let ln = new LayerNorm(2);
    let lo = ln.forward(bx);
    check_close("nn ln row mean", ll.get1(ll.mean(lo, 1), 0), 0.0);
    check_eq("nn ln row spread", string(ll.get2(lo, 0, 1) > 0.999), "true");

    // convolution: ones kernel over 3x3
    let conv = new Conv2D(1, 1, 2, 1, 0, 0);
    conv.W = ll.array(list(list(1.0), list(1.0), list(1.0), list(1.0)), null);
    conv.b = ll.array(list(list(0.0)), null);
    let img = ll.array(list(list(list(
        list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0), list(7.0, 8.0, 9.0)
    ))), null);
    let co = conv.forward(img);
    check_eq("nn conv shape", ll.shape_str(co.shape), "(1, 1, 2, 2)");
    check_close("nn conv 00", ll.get1(ll.array(list(co.data[0]), null), 0), 12.0);
    check_close("nn conv 11", co.data[3], 28.0);
    let cdx = conv.backward(ll.ones(list(1, 1, 2, 2)));
    check_close("nn conv dW0", ll.get2(conv.dW, 0, 0), 12.0);
    check_close("nn conv dx center", cdx.data[4], 4.0);

    // attention
    let att = new Attention(3, 4);
    let seq = ll.array(list(
        list(0.5, -0.2, 0.1), list(0.1, 0.3, -0.4), list(-0.3, 0.2, 0.6)
    ), null);
    let ao = att.forward(seq);
    check_eq("nn attention shape", ll.shape_str(ao.shape), "(3, 3)");
    let adx = att.backward(ll.ones(list(3, 3)));
    check_eq("nn attention dx shape", ll.shape_str(adx.shape), "(3, 3)");

    // embedding
    let emb = new Embedding(5, 3, 1);
    let eo = emb.forward(ll.array(list(0, 2, 2), null));
    check_eq("nn embedding shape", ll.shape_str(eo.shape), "(3, 3)");

    // data loader
    let X = ll.array(list(
        list(1.0, 2.0), list(3.0, 4.0), list(5.0, 6.0), list(7.0, 8.0), list(9.0, 10.0)
    ), null);
    let yv = ll.array(list(0.0, 1.0, 0.0, 1.0, 0.0), null);
    let dl = new DataLoader(X, yv, 2, false, 0);
    check_eq("nn loader batches", dl.num_batches(), "3");
    let bs = dl.batches(0);
    check_eq("nn loader batch rows", bs[0]["X"].shape[0], "2");
    check_eq("nn loader last size", bs[2]["size"], "1");

    // optimiser step
    let q = ll.array(list(list(1.0, 2.0)), null);
    let pl = list(map("name", "q", "value", q, "grad", ll.array(list(list(0.5, -0.5)), null)));
    let sgd = new SGD(pl, 0.1);
    sgd.step(pl);
    check_close("nn sgd step", q.data[0], 0.95);

    // schedules
    check_close("nn lr warmup", nn.lr_cosine(0, 1.0, 0.0, 100, 10), 0.1);
    check_close("nn lr cosine end", nn.lr_cosine(100, 1.0, 0.0, 100, 10), 0.0);
    check_close("nn lr step", nn.lr_step(10, 1.0, 0.5, 5), 0.25);

    // metrics
    let yt = ll.array(list(0, 0, 1, 1), null);
    let sc = ll.array(list(0.1, 0.4, 0.35, 0.8), null);
    check_close("nn roc auc", nn.roc_auc(yt, sc).unwrap(), 0.75);
    let scores = ll.array(list(list(0.1, 0.8, 0.1), list(0.7, 0.2, 0.1), list(0.1, 0.1, 0.8)), null);
    check_close("nn top1", nn.top_k_accuracy(ll.array(list(1, 0, 2), null), scores, 1).unwrap(), 1.0);
    check_close("nn mcc", nn.matthews_corrcoef(ll.array(list(1, 1, 0, 0), null), ll.array(list(1, 0, 1, 0), null)).unwrap(), 0.0);
    check_close("nn balanced acc", nn.balanced_accuracy(ll.array(list(1, 1, 0, 0), null), ll.array(list(1, 0, 1, 0), null)).unwrap(), 0.5);

    // checkpoint round trip
    let ps = list(
        map("name", "W", "value", ll.array(list(list(1.5, 2.5), list(3.5, 4.5)), null)),
        map("name", "b", "value", ll.array(list(list(-1.0, 0.0)), null))
    );
    let sr = nn.save_model("selftest_tmp_nn.json", ps, map("epoch", 3));
    check_eq("nn save ok", string(not sr.is_err()), "true");
    let loaded = nn.load_model("selftest_tmp_nn.json").unwrap();
    check_eq("nn load count", len(loaded["params"]), "2");
    check_close("nn load value", ll.get2(loaded["params"][0]["value"], 1, 1), 4.5);

    // end-to-end: XOR converges with Adam
    let XX = ll.array(list(
        list(0.0, 0.0), list(0.0, 1.0), list(1.0, 0.0), list(1.0, 1.0)
    ), null);
    let YY = ll.array(list(0.0, 1.0, 1.0, 0.0), null);
    let net = new Sequential(list(new Dense(2, 8, 11), new Tanh(), new Dense(8, 1, 12)));
    let nparams = net.params();
    let adam = new Adam(nparams, 0.05);
    let ep = 0;
    let last = 1.0;
    while ep < 2000 {
        let lg = net.forward(XX);
        let l = nn.loss_bce_logits(YY, lg);
        last = l["loss"];
        let _g = net.backward(l["grad"]);
        adam.step(nparams);
        ep += 1;
    }
    check_eq("nn xor converged", string(last < 0.05), "true");
    let pr = net.forward(XX);
    check_eq("nn xor separates", string(pr.data[0] < 0.0 and pr.data[1] > 0.0), "true");
}

fn test_inference() {
    println("[inference]");
    let a = ll.array(list(12.0, 15.0, 9.0, 18.0, 11.0, 14.0, 10.0, 16.0), null);
    check_close("sem", ll.sem(a), 1.1090133968017313);
    let ci = ll.mean_ci(a, 0.95).unwrap();
    check_close("ci mean", ci["mean"], 13.125);
    check_close("ci lo", ci["lo"], 10.502600026581332);
    check_close("ci hi", ci["hi"], 15.747399973418668);
    let t1 = ll.t_test_1samp(a, 12.0).unwrap();
    check_close("t1 t", t1["t"], 1.01441515787309);
    check_close("t1 p", t1["p"], 0.3441572202882883);
    let b = ll.array(list(10.0, 8.0, 12.0, 9.0, 11.0, 7.0), null);
    let t2 = ll.t_test_ind(a, b).unwrap();
    check_close("welch t", t2["t"], 2.692029908967496);
    check_close("welch df", t2["df"], 11.57072725711073);
    check_close("welch p", t2["p"], 0.020146164801847943);
    let chi = ll.chi2_contingency(ll.array(list(list(20.0, 10.0), list(10.0, 20.0)), null)).unwrap();
    check_close("chi2 stat", chi["chi2"], 6.666666666666667);
    check_close("chi2 p", chi["p"], 0.009823274507519186);
    check_eq("chi2 df", chi["df"], "1");
    let pr = ll.pearson_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), ll.array(list(2.0, 4.0, 6.0, 8.0, 10.0), null)).unwrap();
    check_eq("pearson r", string(pr["r"] > 0.9999), "true");
    // missing data
    let nanv = ll.array(list(1.0, nan(), 3.0), null);
    check_close("nansum", ll.nansum(nanv, null), 4.0);
    check_close("nanmean", ll.nanmean(nanv, null), 2.0);
    check_eq("count_valid", ll.count_valid(nanv, null), "2");
    check_close("nanpercentile", ll.nanpercentile(nanv, 50.0), 2.0);
    check_close("weighted_mean", ll.weighted_mean(ll.array(list(1.0, 2.0), null), ll.array(list(1.0, 3.0), null)), 1.75);
}

fn test_distributions2() {
    println("[distributions-2]");
    check_close("t_pdf(0,10)", ll.t_pdf(0.0, 10.0), 0.3891084);
    check_close("chi2_pdf(0,2)", ll.chi2_pdf(0.0, 2.0), 0.5);
    check_close("f_pdf(1,2,10)", ll.f_pdf(1.0, 2.0, 10.0), 0.3348979767);
    check_close("gamma_pdf(2,2,1)", ll.gamma_pdf(2.0, 2.0, 1.0), 0.2706706);
    check_close("beta_pdf(.5,2,3)", ll.beta_pdf(0.5, 2.0, 3.0), 1.5);
    check_close("exp_pdf(1,1)", ll.exp_pdf(1.0, 1.0), 0.3678794);
    check_close("lognorm_pdf(1,0,1)", ll.lognorm_pdf(1.0, 0.0, 1.0), 0.3989423);
    check_close("weibull_pdf(1,1,1)", ll.weibull_pdf(1.0, 1.0, 1.0), 0.3678794);
    check_close("exp_cdf(1,1)", ll.exp_cdf(1.0, 1.0), 0.6321206);
    check_close("gamma_cdf(2,2,1)", ll.gamma_cdf(2.0, 2.0, 1.0), 0.5939942);
    check_close("beta_cdf(.5,2,3)", ll.beta_cdf(0.5, 2.0, 3.0), 0.6875);
    check_close("lognorm_cdf(1,0,1)", ll.lognorm_cdf(1.0, 0.0, 1.0), 0.5);
    check_close("weibull_cdf(1,1,1)", ll.weibull_cdf(1.0, 1.0, 1.0), 0.6321206);
    check_close("binom_pmf(3,10,.5)", ll.binom_pmf(3, 10, 0.5), 0.1171875);
    check_close("poisson_pmf(3,2)", ll.poisson_pmf(3, 2.0), 0.1804470);
    check_close("geom_pmf(2,.5)", ll.geom_pmf(2, 0.5), 0.125);
    check_close("nbinom_pmf(2,3,.5)", ll.nbinom_pmf(2, 3.0, 0.5), 0.1875);
    check_close("hypergeom_pmf", ll.hypergeom_pmf(1, 10, 4, 3), 0.5);
    check_close("f_ppf(.95,2,10)", ll.f_ppf(0.95, 2.0, 10.0), 4.102821);
    check_close("gamma_ppf(.5,2,1)", ll.gamma_ppf(0.5, 2.0, 1.0), 1.678347);
    check_close("beta_ppf(.5,2,2)", ll.beta_ppf(0.5, 2.0, 2.0), 0.5);
    check_close("exp_ppf(.5,1)", ll.exp_ppf(0.5, 1.0), 0.6931472);
    check_close("weibull_ppf(.5,2,1)", ll.weibull_ppf(0.5, 2.0, 1.0), 0.8325546);
    check_close("ln_choose(10,3)", ll.ln_choose(10.0, 3.0), 4.7874917);
    check_eq("choose(10,3)", ll.choose(10, 3), "120.0");
}

fn test_descriptives() {
    println("[descriptives]");
    let a = ll.array(list(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0), null);
    check_close("geometric_mean", ll.geometric_mean(a), 4.6032156);
    check_close("harmonic_mean", ll.harmonic_mean(a), 4.2017507);
    check_close("trimmed_mean", ll.trimmed_mean(a, 0.25), 4.5);
    check_close("winsorized_mean", ll.winsorized_mean(a, 0.25), 4.625);
    check_close("mad", ll.mad(a), 0.5);
    check_close("mad_normal", ll.mad_normal(a), 0.7413011);
    check_close("iqr", ll.iqr(a), 1.5);
    check_close("cv", ll.cv(a), 0.4276180);
    check_close("central_moment 3", ll.central_moment(a, 3), 5.25);
    check_close("skewness_corrected", ll.skewness_corrected(a), 0.8184876);
    check_close("kurtosis_corrected", ll.kurtosis_corrected(a), 0.940625);
    check_close("skewness_pearson", ll.skewness_pearson(a), 0.7015608);
    check_close("entropy", ll.entropy(a, null), 1.4941751);
    check_close("percentile_rank", ll.percentile_rank(a, 5.0), 62.5);
    check_eq("rankdata", string(ll.rankdata(a).to_list()), "[1.0, 3.0, 3.0, 3.0, 5.5, 5.5, 7.0, 8.0]");
    check_close("robust_zscore", ll.get1(ll.robust_zscore(a), 0), -3.3724487509804084);
    let five = ll.five_number(a);
    check_close("five q1", five["q1"], 4.0);
    check_close("five fence", five["upper_fence"], 7.75);
    let md = ll.modes(a).unwrap();
    check_eq("modes value", md["values"].str(), "[4.0]");
    check_eq("modes count", md["counts"].str(), "[3]");
    let x = ll.array(list(list(1.0, 10.0), list(3.0, 20.0), list(5.0, 30.0)), null);
    check_eq("quantile_axis 0", string(ll.quantile_axis(x, 50.0, 0).to_list()), "[3.0, 20.0]");
    check_close("quantile_axis 1", ll.get1(ll.quantile_axis(x, 50.0, 1), 0), 5.5);
    check_eq("winsorize", string(ll.winsorize(a, 0.25).to_list()), "[4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.5, 5.5]");
}

fn test_hypothesis() {
    println("[hypothesis]");
    let g1 = ll.array(list(1.0, 2.0, 3.0), null);
    let g2 = ll.array(list(4.0, 5.0, 6.0), null);
    let g3 = ll.array(list(7.0, 8.0, 9.0), null);
    let av = ll.anova_oneway(list(g1, g2, g3)).unwrap();
    check_close("anova F", av["f"], 27.0);
    check_close("anova p", av["p"], 0.001);
    check_close("anova eta2", av["eta_sq"], 0.9);
    let x = ll.array(list(10.0, 12.0, 14.0, 16.0, 18.0), null);
    let y = ll.array(list(9.0, 10.0, 13.0, 13.0, 16.0), null);
    let tp = ll.t_test_paired(x, y).unwrap();
    check_close("paired t", tp["t"], 4.8107024);
    check_close("paired p", tp["p"], 0.00858091872192479);
    let mw = ll.mann_whitney_u(g1, g3).unwrap();
    check_close("mwu u", mw["u"], 0.0);
    check_close("mwu p exact", mw["p"], 0.1);
    check_eq("mwu method", mw["method"], "exact");
    let wx = ll.wilcoxon_signed_rank(x, null, 0.0).unwrap();
    check_close("wilcoxon p", wx["p"], 0.0625);
    let kw = ll.kruskal_wallis(list(g1, g2, g3)).unwrap();
    check_close("kruskal h", kw["h"], 7.2);
    check_close("kruskal p", kw["p"], 0.0273237);
    let fm = ll.array(list(list(1.0, 2.0, 3.0), list(1.0, 2.0, 3.0), list(1.0, 2.0, 3.0), list(1.0, 2.0, 3.0)), null);
    let fr = ll.friedman_test(fm).unwrap();
    check_close("friedman q", fr["q"], 8.0);
    check_close("friedman p", fr["p"], 0.01831563888873422);
    let gof = ll.chi2_gof(ll.array(list(10.0, 20.0, 30.0, 40.0), null), null).unwrap();
    check_close("gof chi2", gof["chi2"], 20.0);
    check_close("gof p", gof["p"], 0.00016974243555278878);
    let fe = ll.fisher_exact(3, 1, 1, 3).unwrap();
    check_close("fisher p", fe["p"], 0.4857143);
    check_close("fisher OR", fe["odds_ratio"], 9.0);
    let mc = ll.mcnemar_test(10, 2, false).unwrap();
    check_close("mcnemar chi2", mc["chi2"], 4.0833333);
    let mce = ll.mcnemar_test(10, 2, true).unwrap();
    check_close("mcnemar exact", mce["p"], 0.0385742);
    let p1 = ll.prop_test_1samp(60, 100, 0.5).unwrap();
    check_close("prop1 z", p1["z"], 2.0);
    check_close("prop1 p", p1["p"], 0.0455003);
    let p2 = ll.prop_test_2samp(60, 100, 50, 100).unwrap();
    check_close("prop2 z", p2["z"], 1.4213381);
    let sg = ll.sign_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), null, 2.0).unwrap();
    check_close("sign p", sg["p"], 0.625);
    let zt = ll.z_test_1samp(x, 10.0, 4.0).unwrap();
    check_close("ztest z", zt["z"], 2.2360680);
    let pt = ll.t_test_ind_pooled(g1, g2).unwrap();
    check_close("pooled t", pt["t"], -3.6742346);
    let fv = ll.f_test_var(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), ll.array(list(2.0, 4.0, 6.0, 8.0, 10.0), null)).unwrap();
    check_close("f_test_var", fv["f"], 0.25);
    let jb = ll.jarque_bera(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), null)).unwrap();
    check_close("jarque_bera", jb["jb"], 0.5673375);
    let kt = ll.kendall_tau(x, x).unwrap();
    check_close("kendall tau", kt["tau"], 1.0);
    check_close("kendall p exact", kt["p"], 0.016666666666666666);
    let sp = ll.spearman_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), ll.array(list(2.0, 1.0, 4.0, 3.0, 5.0), null)).unwrap();
    check_close("spearman rho", sp["rho"], 0.8);
    check_close("spearman p", sp["p"], 0.1040880);
    let pc = ll.partial_corr(x, ll.array(list(2.0, 4.0, 6.0, 8.0, 10.0), null), list()).unwrap();
    check_close("partial r", pc["r"], 1.0);
    let adj = ll.p_adjust(ll.array(list(0.01, 0.04, 0.03, 0.005), null), "holm", 0.05).unwrap();
    check_eq("p_adjust holm", string(adj["p_adjusted"].to_list()), "[0.03, 0.06, 0.06, 0.02]");
    let adjb = ll.p_adjust(ll.array(list(0.01, 0.04, 0.03, 0.005), null), "fdr_bh", 0.05).unwrap();
    check_eq("p_adjust bh", string(adjb["p_adjusted"].to_list()), "[0.02, 0.04, 0.04, 0.02]");
    check_close("cohens_d", ll.cohens_d(g1, g3), -6.0);
    check_close("hedges_g", ll.hedges_g(g1, g3), -4.8);
    check_close("eta_squared_f", ll.eta_squared_f(27.0, 2.0, 6.0), 0.9);
    check_close("cramers_v", ll.cramers_v(6.6666667, 60.0, 2, 2), 0.3333333);
    let orr = ll.odds_ratio(3, 1, 1, 3);
    check_close("odds_ratio", orr["odds_ratio"], 9.0);
    let rr = ll.risk_ratio(10, 100, 5, 100);
    check_close("risk_ratio", rr["risk_ratio"], 2.0);
    check_close("cliffs_delta", ll.cliffs_delta(ll.array(list(3.0, 4.0, 5.0), null), ll.array(list(1.0, 2.0, 3.0), null)), 0.8888889);
    check_close("power_z", ll.power_z_test(0.5, 64, 0.05), 0.9793266);
    check_eq("sample_size_z", ll.sample_size_z(0.5, 0.8, 0.05), "63");
    let gr = ll.grubbs_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 100.0), null), 0.05).unwrap();
    check_close("grubbs g", gr["g"], 2.0399410);
    check_eq("grubbs outlier", gr["is_outlier"], "true");
    let lev = ll.levene_test(list(ll.array(list(1.0, 2.0, 3.0, 4.0), null), ll.array(list(2.0, 4.0, 6.0, 8.0), null)), "mean").unwrap();
    check_close("levene f", lev["f"], 2.4);
    let bar = ll.bartlett_test(list(
        ll.array(list(72.0, 68.0, 75.0, 70.0, 74.0, 71.0), null),
        ll.array(list(78.0, 82.0, 80.0, 76.0, 79.0, 81.0), null),
        ll.array(list(85.0, 88.0, 84.0, 90.0, 87.0, 86.0), null)
    )).unwrap();
    check_close("bartlett chi2", bar["chi2"], 0.20166995174159033);
    check_close("bartlett pooled var", bar["pooled_var"], 5.333333333333332);
    let ks2 = ll.ks_test_2samp(g1, g3).unwrap();
    check_close("ks2 d", ks2["d"], 1.0);
    check_close("ks2 p exact", ks2["p"], 0.1);
    let ks1 = ll.ks_test_1samp(ll.array(list(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), null), fn(v) {
        if v < 0.0 {
            return 0.0;
        }
        if v > 1.0 {
            return 1.0;
        }
        return v;
    }).unwrap();
    check_close("ks1 d", ks1["d"], 0.1);
    let rt = ll.runs_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0), null), "median").unwrap();
    check_eq("runs", rt["runs"], "2");
    check_close("runs p", rt["p"], 0.0562097);
    let om = ll.outlier_mask_iqr(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0, 100.0), null), 1.5);
    check_eq("outlier mask", string(om.to_list()), "[false, false, false, false, false, true]");
    let boot = ll.bootstrap_ci(x, fn(v) {
        let acc = 0.0;
        let i = 0;
        while i < len(v) {
            acc += v[i];
            i += 1;
        }
        return acc / float(len(v));
    }, 300, 0.95, 7).unwrap();
    check_eq("bootstrap contains estimate", string(boot["lo"] <= boot["estimate"]) + string(boot["estimate"] <= boot["hi"]), "truetrue");
    let pm = ll.permutation_test(ll.array(list(1.0, 2.0, 3.0, 4.0, 5.0), null), ll.array(list(11.0, 12.0, 13.0, 14.0, 15.0), null), 300, 3).unwrap();
    check_eq("permutation p small", string(pm["p"] < 0.05), "true");
    let pw = ll.pairwise_t_test(list(ll.array(list(1.0, 2.0, 3.0, 2.0), null), ll.array(list(4.0, 5.0, 6.0, 5.0), null), ll.array(list(7.0, 8.0, 9.0, 8.0), null)), "holm").unwrap();
    check_close("pairwise t 2-1", ll.get2(pw["t"], 1, 0), -5.1961524);
    check_close("pairwise holm adj", ll.get2(pw["p_adjusted"], 1, 0), 0.004044735481085304);
    let tw = ll.anova_twoway(ll.array(list(list(10.0, 12.0, 14.0), list(13.0, 15.0, 18.0), list(15.0, 18.0, 20.0)), null)).unwrap();
    check_close("anova_twoway ss_total", tw["ss_total"], 82.0);
    check_close("anova_twoway f_a", tw["f_a"], 146.0);
}

fn test_timeseries() {
    println("[timeseries]");
    rnd.set_seed(1);
    let e = rnd.normal_array(list(400));
    let xs = list();
    let prev = 0.0;
    let i = 0;
    while i < 400 {
        prev = 0.8 * prev + e.data[i];
        xs.push(prev);
        i += 1;
    }
    let ar = ll.array(xs, null);
    let a = ll.acf(ar, 5).unwrap();
    check_close("acf(1) ~ phi", ll.get1(a["acf"], 1), 0.7625224050302979);
    let p = ll.pacf(ar, 5).unwrap();
    check_eq("pacf lag2 small", string(mf_abs(ll.get1(p["pacf"], 2)) < 0.1), "true");
    let lb = ll.ljung_box(ar, 10, 0).unwrap();
    check_eq("ljung_box rejects", string(lb["p"] < 0.01), "true");
    rnd.set_seed(99);
    let wn = rnd.normal_array(list(400));
    let lb2 = ll.ljung_box(wn, 10, 0).unwrap();
    check_eq("white noise not rejected", string(lb2["p"] > 0.05), "true");
    let s = ll.array(list(10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0), null);
    let si = ll.seasonal_index(s, 4).unwrap();
    check_eq("seasonal index", string(si["index"].to_list()), "[0.4, 0.8, 1.2, 1.6]");
    let ds = ll.deseasonalize(s, 4).unwrap();
    check_close("deseasonalized", ll.get1(ds, 0), 25.0);
    let tri = ll.array(list(1.0, 3.0, 6.0, 10.0, 15.0, 21.0), null);
    check_eq("diff_n 1", string(ll.diff_n(tri, 1, 1).unwrap().to_list()), "[2.0, 3.0, 4.0, 5.0, 6.0]");
    check_eq("diff_n 2", string(ll.diff_n(tri, 2, 1).unwrap().to_list()), "[1.0, 1.0, 1.0, 1.0]");
    let back = ll.integrate_n(ll.diff_n(tri, 2, 1).unwrap(), 2, 1, ll.array(list(1.0, 3.0), null)).unwrap();
    check_eq("integrate_n roundtrip", string(back.to_list()), "[1.0, 3.0, 6.0, 10.0, 15.0, 21.0]");
    let rm = ll.rolling_mean(tri, 3).unwrap();
    check_close("rolling_mean", ll.get1(rm, 2), 3.3333333);
    let rs = ll.rolling_std(tri, 3).unwrap();
    check_close("rolling_std", ll.get1(rs, 2), 2.5166114784235836);
    let cc = ll.cross_correlation(tri, tri, 2).unwrap();
    check_close("cross_correlation lag0", ll.get1(cc["ccf"], 2), 1.0);
}

fn test_diagnostics() {
    println("[diagnostics]");
    let X = ll.array(list(
        list(1.0, 0.0), list(2.0, 1.0), list(3.0, 0.5), list(4.0, 2.0),
        list(5.0, 1.5), list(6.0, 0.0), list(7.0, 1.0), list(8.0, 2.5)
    ), null);
    let y = ll.array(list(3.1, 4.9, 6.4, 7.2, 9.1, 12.0, 13.1, 12.9), null);
    let m = ll.ols(X, y, true).unwrap();
    let ci = ll.coef_ci(m, 0.95).unwrap();
    check_close("coef_ci tcrit", ci["t_crit"], 2.5705818);
    check_close("coef_ci lo0", ll.get1(ci["lo"], 0), 1.1265942587753883);
    check_close("durbin_watson", ll.durbin_watson(m["resid"]), 2.4852413);
    let v = ll.vif(X);
    check_close("vif", ll.get1(v, 0), 1.3334489937543372);
    let inf = ll.influence(X, y, true).unwrap();
    let lev = inf["leverage"];
    check_close("leverage sums to p", ll.sum(lev, null), 3.0);
    check_close("cooks max", ll.max(inf["cooks_distance"], null), 1.1932327260531617);
    let rs = ll.residual_summary(m["resid"]).unwrap();
    check_close("residual mean 0", rs["mean"], 0.0);
    check_eq("residual jb not rejected", string(rs["jb_p"] > 0.05), "true");
}

fn mf_abs(v: float) -> float {
    if v < 0.0 {
        return -v;
    }
    return v;
}

// ---------------------------------------------------------------------------
// benchmarks
// ---------------------------------------------------------------------------

fn cmd_bench() {
    println("landlord bench (tree engine timings)");
    let n = 1000000;
    let a = ll.arange(0.0, float(n), 1.0);
    let t0 = now_ms();
    let s = ll.add(a, 1.0);
    let t1 = now_ms();
    println("add 1M floats:            " + fmt.pad_l(string(t1 - t0), 6) + " ms");
    t0 = now_ms();
    let m = ll.mean(a, null);
    t1 = now_ms();
    println("mean 1M floats:           " + fmt.pad_l(string(t1 - t0), 6) + " ms  (mean=" + string(m) + ")");
    t0 = now_ms();
    let v = ll.arange(0.0, 1000.0, 1.0);
    let va = v.reshape(list(100, 10));
    let vb = manip.transpose_axes(va, list(1, 0));
    let mm = ll.matmul(va, vb);
    t1 = now_ms();
    println("matmul 100x10 * 10x100:   " + fmt.pad_l(string(t1 - t0), 6) + " ms  (sum=" + string(ll.sum(mm, null)) + ")");
    t0 = now_ms();
    let vec = ll.arange(0.0, 100000.0, 1.0);
    let shuffled = rnd.permutation(100000);
    let taken = ll.take(vec, shuffled);
    let sorted = manip.sort(taken, false);
    t1 = now_ms();
    println("sort 100K floats:         " + fmt.pad_l(string(t1 - t0), 6) + " ms  (first=" + string(ll.get1(sorted, 0)) + ")");
    t0 = now_ms();
    let fft_in = ll.arange(0.0, 65536.0, 1.0);
    let spec = num.fft(fft_in);
    t1 = now_ms();
    println("FFT 64K points:           " + fmt.pad_l(string(t1 - t0), 6) + " ms");
    t0 = now_ms();
    rnd.set_seed(1);
    let normals = rnd.normal_array(list(100000));
    t1 = now_ms();
    println("100K normals:             " + fmt.pad_l(string(t1 - t0), 6) + " ms  (mean=" + string(stats.mean(normals, null)) + ")");
    let keys = list();
    let vals = list();
    let j = 0;
    while j < 10000 {
        keys.push("k" + string(j % 50));
        vals.push(float(j));
        j += 1;
    }
    t0 = now_ms();
    let df = ll.dataframe(map(
        "k", keys,
        "v", vals
    ));
    let g = df.groupby("k", map("total", fn(rows) {
        let acc = 0.0;
        let i = 0;
        while i < len(rows) {
            acc += float(rows[i]["v"]);
            i += 1;
        }
        return acc;
    }));
    t1 = now_ms();
    println("groupby 10K rows x50:     " + fmt.pad_l(string(t1 - t0), 6) + " ms  (" + string(g.row_count()) + " groups)");
    t0 = now_ms();
    let big = ll.arange(0.0, 400000.0, 1.0).reshape(list(400, 1000));
    let sl = ll.slice(big, list(list(null, null, 2), list(10, 990, 3)));
    t1 = now_ms();
    println("slice 400x1000 -> " + string(sl.shape[0]) + "x" + string(sl.shape[1]) + ": " + fmt.pad_l(string(t1 - t0), 6) + " ms");
    t0 = now_ms();
    let red = ll.sum(big, 1);
    t1 = now_ms();
    println("sum axis1 400x1000:       " + fmt.pad_l(string(t1 - t0), 6) + " ms  (first=" + string(ll.get1(red, 0)) + ")");
    t0 = now_ms();
    let sv = ll.svd(ll.hilbert(40)).unwrap();
    t1 = now_ms();
    println("SVD 40x40 (hilbert):      " + fmt.pad_l(string(t1 - t0), 6) + " ms  (smax=" + string(ll.get1(sv["s"], 0)) + ")");
    // OLS on 4000 rows x 3 predictors (design 4000x4)
    let rows = list();
    let ys = list();
    let r = 0;
    while r < 4000 {
        let x1 = float(r % 97) / 97.0;
        let x2 = float(r % 31) / 31.0;
        let x3 = float(r % 13) / 13.0;
        rows.push(list(x1, x2, x3));
        ys.push(1.5 + 2.0 * x1 - 1.0 * x2 + 0.5 * x3);
        r += 1;
    }
    t0 = now_ms();
    let bm = ll.ols(ll.array(rows, null), ll.array(ys, null), true).unwrap();
    t1 = now_ms();
    println("OLS 4000x4:               " + fmt.pad_l(string(t1 - t0), 6) + " ms  (r2=" + ll.fmt_float(bm["r2"], 4) + ")");
    println("");
    println("-- size sweep (add + mean), for the README envelope --");
    let sizes = list(1000, 10000, 100000, 1000000);
    let si = 0;
    while si < len(sizes) {
        let n2 = sizes[si];
        let vec = ll.arange(0.0, float(n2), 1.0);
        t0 = now_ms();
        let out2 = ll.add(vec, 1.0);
        t1 = now_ms();
        let ta = t1 - t0;
        t0 = now_ms();
        let m2 = ll.mean(out2, null);
        t1 = now_ms();
        println("  n=" + fmt.pad_l(string(n2), 8) + "  add " + fmt.pad_l(string(ta), 5) + " ms   mean " + fmt.pad_l(string(t1 - t0), 5) + " ms");
        si += 1;
    }
}


// ---------------------------------------------------------------------------
// numpy surface: dtypes, constructors, advanced indexing, ufunc methods,
// aggregations, Generator, linalg/fft/poly extras and .npy IO
// ---------------------------------------------------------------------------

fn test_numpy_surface() {
    println("[numpy-surface]");

    // ---- phase 1: named dtypes ----
    let ints = ll.array(list(1, 2, 300), null);
    check_eq("dtype_of int array", ll.dtype_of(ints), "int64");
    check_eq("astype uint8 wraps", string(ll.astype(ints, "uint8").to_list()), "[1, 2, 44]");
    check_eq("astype int8 wraps", string(ll.astype(ll.array(list(-1, -129, 127, 128), null), "int8").to_list()), "[-1, 127, 127, -128]");
    check_eq("uint8 name survives", ll.dtype_of(ll.astype(ints, "uint8")), "uint8");
    check_eq("iinfo int8 min", ll.iinfo("int8")["min"], "-128");
    check_eq("iinfo uint8 max", ll.iinfo("uint8")["max"], "255");
    check_close("finfo float32 eps", ll.finfo("float32")["eps"], 1.1920928955078125e-07);
    check_eq("dtype_info itemsize", ll.dtype_info("int16")["itemsize"], "2");
    check_eq("promote uint8+int8", ll.promote_types("uint8", "int8"), "int16");
    check_eq("promote int64+uint64", ll.promote_types("int64", "uint64"), "float64");
    check_eq("can_cast uint8->int16", ll.can_cast("uint8", "int16"), "true");
    check_eq("can_cast int8->uint8", ll.can_cast("int8", "uint8"), "false");
    check_eq("can_cast unsafe", ll.can_cast("int8", "uint8", "unsafe"), "true");
    check_eq("astype bool", string(ll.astype(ll.array(list(0.0, 2.0, -1.0), null), "bool").to_list()), "[false, true, true]");

    // ---- phase 3: constructors ----
    check_eq("empty int32", ll.dtype_of(ll.empty(list(2, 2), "int32")), "int32");
    check_eq("identity", string(ll.identity(2, "int").to_list()), "[[1, 0], [0, 1]]");
    check_eq("diagflat k=1", string(ll.diagflat(ll.array(list(1, 2), null), 1).to_list()), "[[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]");
    check_eq("tri", string(ll.tri(2, 3, 0, "int").to_list()), "[[1, 0, 0], [1, 1, 0]]");
    let ti = ll.triu_indices(3, 0, null);
    check_eq("triu_indices rows", string(ti[0].to_list()), "[0, 0, 0, 1, 1, 2]");
    check_eq("tril_indices cols", string(ll.tril_indices(2, 0, 3)[1].to_list()), "[0, 0, 1]");
    check_eq("indices shape", ll.shape_str(ll.indices(list(2, 3)).shape), "(2, 2, 3)");
    check_eq("fromfunction", string(ll.fromfunction(fn(ix) { return float(ix[0] * 10 + ix[1]); }, list(2, 3), "int").to_list()), "[[0, 1, 2], [10, 11, 12]]");
    check_eq("fromiter", string(ll.fromiter(list(1, 2, 3, 4), "uint8", 3).to_list()), "[1, 2, 3]");
    check_eq("geomspace", string(ll.geomspace(1.0, 1000.0, 4, true).to_list()), "[1.0, 10.0, 100.0, 1000.0]");
    check_eq("atleast_3d", ll.shape_str(ll.atleast_3d(ll.array(list(1, 2, 3), null)).shape), "(1, 3, 1)");
    check_eq("frombuffer uint8", string(ll.frombuffer(hex_decode("0102ff"), "uint8", null, 0).to_list()), "[1, 2, 255]");
    check_eq("frombuffer int8", string(ll.frombuffer(hex_decode("0102ff"), "int8", null, 0).to_list()), "[1, 2, -1]");

    // ---- phase 4: advanced indexing ----
    let a23 = ll.array(list(list(10, 20, 30), list(40, 50, 60)), null);
    let pick = ll.array(list(list(2, 1, 0), list(0, 0, 1)), null);
    check_eq("take_along_axis", string(ll.take_along_axis(a23, pick, 1).to_list()), "[[30, 20, 10], [40, 40, 50]]");
    let scatter = ll.zeros(list(2, 3));
    ll.put_along_axis(scatter, pick, ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null), 1);
    check_eq("put_along_axis", string(scatter.to_list()), "[[3.0, 2.0, 1.0], [5.0, 6.0, 0.0]]");
    check_eq("ix_ shapes", ll.shape_str(ll.ix_(list(ll.array(list(0, 2), null), ll.array(list(1), null)))[0].shape), "(2, 1)");
    check_eq("choose_index", string(ll.choose_index(ll.array(list(0, 1, 0), null), list(ll.array(list(1, 2, 3), null), ll.array(list(9, 8, 7), null))).to_list()), "[1.0, 8.0, 3.0]");
    check_eq("extract", string(ll.extract(ll.greater(a23, 25.0), a23).to_list()), "[30, 40, 50, 60]");
    let placed = ll.zeros(list(2, 3));
    ll.place(placed, ll.greater(a23, 25.0), list(7.0));
    check_eq("place", string(placed.to_list()), "[[0.0, 0.0, 7.0], [7.0, 7.0, 7.0]]");
    let masked = ll.zeros(list(2, 3));
    ll.putmask(masked, ll.greater(a23, 25.0), list(1.0, 2.0));
    check_eq("putmask cycles", string(masked.to_list()), "[[0.0, 0.0, 1.0], [2.0, 1.0, 2.0]]");
    check_eq("broadcast_arrays", ll.shape_str(ll.broadcast_arrays(list(ll.zeros(list(2, 1)), ll.zeros(list(1, 3))))[1].shape), "(2, 3)");
    let blk = ll.block(list(list(ll.array(list(list(1, 2)), null), ll.array(list(list(3, 4)), null)), list(ll.array(list(list(5, 6)), null), ll.array(list(list(7, 8)), null))));
    check_eq("block", string(blk.to_list()), "[[1, 2, 3, 4], [5, 6, 7, 8]]");
    check_eq("column_stack", string(ll.column_stack(list(ll.array(list(1, 2, 3), null), ll.array(list(4, 5, 6), null))).to_list()), "[[1, 4], [2, 5], [3, 6]]");
    check_eq("hsplit parts", string(len(ll.hsplit(a23, 3))), "3");
    check_eq("vsplit first", string(ll.vsplit(a23, 2)[0].to_list()), "[[10, 20, 30]]");

    // ---- phase 5: ufunc methods ----
    let fr = ll.frexp(ll.array(list(0.0, 1.0, 3.0, -4.0), null));
    check_eq("frexp mantissa", string(fr["mantissa"].to_list()), "[0.0, 0.5, 0.75, -0.5]");
    check_eq("frexp exponent", string(fr["exponent"].to_list()), "[0, 1, 2, 3]");
    check_eq("ldexp roundtrip", string(ll.ldexp(fr["mantissa"], fr["exponent"]).to_list()), "[0.0, 1.0, 3.0, -4.0]");
    let mf = ll.modf(ll.array(list(3.75, -2.5), null));
    check_eq("modf fractional", string(mf["fractional"].to_list()), "[0.75, -0.5]");
    check_eq("modf integral", string(mf["integral"].to_list()), "[3.0, -2.0]");
    let dm = ll.divmod(ll.array(list(7, -7), null), ll.array(list(3, 3), null));
    check_eq("divmod quotient", string(dm["quotient"].to_list()), "[2.0, -3.0]");
    check_eq("divmod remainder", string(dm["remainder"].to_list()), "[1.0, 2.0]");
    check_eq("fmax ignores nan", string(ll.fmax(ll.array(list(1.0, nan(), 3.0), null), ll.array(list(2.0, 5.0, nan()), null)).to_list()), "[2.0, 5.0, 3.0]");
    check_eq("fmin ignores nan", string(ll.fmin(ll.array(list(1.0, nan(), 3.0), null), ll.array(list(2.0, 5.0, nan()), null)).to_list()), "[1.0, 5.0, 3.0]");
    check_eq("ufunc_reduce axis1", string(ll.ufunc_reduce(a23, "add", 1).to_list()), "[60.0, 150.0]");
    check_eq("ufunc_reduce maximum axis0", string(ll.ufunc_reduce(a23, "maximum", 0).to_list()), "[40.0, 50.0, 60.0]");
    check_eq("ufunc_accumulate flat", string(ll.ufunc_accumulate(ll.array(list(1, 2, 3), null), "multiply", null).to_list()), "[1.0, 2.0, 6.0]");
    check_eq("ufunc_outer", string(ll.ufunc_outer(ll.array(list(1, 2), null), ll.array(list(3, 4, 5), null), "multiply").to_list()), "[[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]]");
    let at_target = ll.zeros(list(5));
    ll.ufunc_at(at_target, ll.array(list(0, 2, 2), null), ll.array(list(1.0, 2.0, 3.0), null), "add");
    check_eq("ufunc_at", string(at_target.to_list()), "[1.0, 0.0, 5.0, 0.0, 0.0]");

    // ---- phase 6: aggregations ----
    let gappy = ll.array(list(1.0, nan(), 3.0, 4.0), null);
    check_close("nanquantile median", ll.nanquantile(gappy, 0.5), 3.0);
    check_close("nanquantile max", ll.nanquantile(gappy, 1.0), 4.0);
    check_eq("nancumsum", string(ll.nancumsum(gappy, null).to_list()), "[1.0, 1.0, 4.0, 8.0]");
    check_eq("nancumprod", string(ll.nancumprod(ll.array(list(2.0, nan(), 3.0), null), null).to_list()), "[2.0, 2.0, 6.0]");
    check_close("average weighted", ll.average(ll.array(list(1.0, 2.0, 3.0), null), list(1.0, 1.0, 2.0), null, false), 2.25);
    let avg_ret = ll.average(ll.array(list(1.0, 2.0, 3.0), null), list(1.0, 1.0, 2.0), null, true);
    check_close("average sum_of_weights", avg_ret["sum_of_weights"], 4.0);
    let h = ll.histogram(ll.array(list(1.0, 2.0, 2.0, 3.0, 5.0), null), 4, list(1.0, 5.0), false, null);
    check_eq("histogram counts", string(h["hist"].to_list()), "[1.0, 2.0, 1.0, 1.0]");
    check_eq("histogram edges", string(h["edges"].to_list()), "[1.0, 2.0, 3.0, 4.0, 5.0]");

    // ---- set operations & bin strategies ----
    let sets_a = ll.array(list(3, 1, 2, 2, 5), null);
    let sets_b = ll.array(list(2, 4, 3, 8), null);
    check_eq("intersect1d", ll.intersect1d(sets_a, sets_b, false).str(), "[2, 3]");
    check_eq("intersect1d assume_unique", ll.intersect1d(sets_a, sets_b, true).str(), "[2, 2, 3]");
    check_eq("union1d", ll.union1d(sets_a, sets_b).str(), "[1, 2, 3, 4, 5, 8]");
    check_eq("setdiff1d", ll.setdiff1d(sets_a, sets_b, false).str(), "[1, 5]");
    check_eq("setdiff1d unsorted au", ll.setdiff1d(sets_a, sets_b, true).str(), "[1, 5]");
    check_eq("setxor1d", ll.setxor1d(sets_a, sets_b, false).str(), "[1, 4, 5, 8]");
    check_eq("in1d", ll.in1d(sets_a, sets_b, false).str(), "[true, false, true, true, false]");
    check_eq("in1d invert", ll.in1d(sets_a, sets_b, true).str(), "[false, true, false, false, true]");
    check_eq("in1d empty test", ll.in1d(sets_a, ll.array(list(), null), false).str(), "[false, false, false, false, false]");
    check_eq("arange float len", ll.arange(0.3, 0.9, 0.1).size(), "7");
    check_close("arange float last", ll.get1(ll.arange(0.3, 0.9, 0.1), 6), 0.9);
    check_eq("arange float back empty", ll.arange(1.0, 5.0, -0.5).size(), "0");
    check_eq("linspace num1 noend", ll.linspace(3.0, 9.0, 1, false).str(), "[3.0]");
    check_eq("linspace num0", ll.linspace(0.0, 1.0, 0, true).size(), "0");
    check_eq("linspace pinned stop", ll.linspace(0.1, 0.9, 3, true).str(), "[0.1, 0.5, 0.9]");
    check_eq("histogram_bin_edges int", ll.histogram_bin_edges(ll.array(list(1.0, 2.0, 3.0), null), 2, list(1.0, 3.0), null).str(), "[1.0, 2.0, 3.0]");
    check_eq("histogram_bin_edges sturges", ll.histogram_bin_edges(ll.array(list(1.0, 2.0, 3.0, 4.0), null), "sturges", null, null).size(), "4");
    check_eq("histogram_bin_edges fd const", ll.histogram_bin_edges(ll.array(list(2.0, 2.0, 2.0), null), "fd", null, null).size(), "2");
    check_eq("histogram sturges counts", string(ll.histogram(ll.array(list(1.0, 2.0, 3.0, 4.0), null), "sturges", null, false, null)["hist"].to_list()), "[1.0, 1.0, 2.0]");
    check_eq("histogram fd range", string(ll.histogram(ll.array(list(0.5, 1.5, 2.5), null), "fd", list(0.0, 3.0), false, null)["hist"].to_list()), "[1.0, 1.0, 1.0]");
    let hd = ll.histogramdd(ll.array(list(list(0.1, 0.1), list(0.9, 0.9), list(0.5, 0.5)), null), 2);
    check_eq("histogramdd shape", ll.shape_str(hd["hist"].shape), "(2, 2)");
    check_eq("searchsorted", string(ll.searchsorted(ll.array(list(1.0, 3.0, 5.0), null), list(0.0, 3.0, 6.0), "left").to_list()), "[0, 1, 3]");
    check_eq("searchsorted right", string(ll.searchsorted(ll.array(list(1.0, 3.0, 5.0), null), list(3.0), "right").to_list()), "[2]");
    check_eq("ediff1d", string(ll.ediff1d(ll.array(list(1.0, 4.0, 9.0), null), list(99.0), list(-1.0)).to_list()), "[-1.0, 3.0, 5.0, 99.0]");
    check_close("trapezoid", ll.trapezoid(ll.array(list(1.0, 2.0, 3.0), null), null, 1.0, null), 4.0);

    // ---- phase 7: Generator ----
    let rng = ll.default_rng(42);
    check_eq("default_rng random", rng.random(list(3)).str(), "[0.0784, 0.6485, 0.6284]");
    check_eq("default_rng reproducible", ll.default_rng(42).random(list(3)).str(), ll.default_rng(42).random(list(3)).str());
    check_eq("integers in range", rng.integers(0, 10, list(1)).data[0] < 10, "true");
    let legacy = ll.legacy_rng(0);
    check_eq("MT19937 matches numpy", legacy.random(list(3)).str(), "[0.5488, 0.7152, 0.6028]");
    check_eq("permutation sorted", string(ll.sort(rng.permutation(5), false).to_list()), "[0, 1, 2, 3, 4]");
    let drawn = rng.choice(ll.array(list(10, 20, 30), null), list(3), false, null);
    check_eq("choice without replacement", string(len(drawn.to_list())), "3");
    let mv = rng.multivariate_normal(list(0.0, 0.0), list(list(1.0, 0.5), list(0.5, 2.0)), 4);
    check_eq("multivariate_normal shape", ll.shape_str(mv.shape), "(4, 2)");

    // ---- phase 8: linalg extras ----
    let m2 = ll.array(list(list(1.0, 2.0), list(3.0, 4.0)), null);
    let n2 = ll.array(list(list(5.0, 6.0), list(7.0, 8.0)), null);
    check_close("vdot", ll.vdot(m2, n2), 70.0);
    check_eq("inner", string(ll.inner(m2, n2).to_list()), "[[17.0, 23.0], [39.0, 53.0]]");
    let chain = ll.multi_dot(list(ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null), ll.array(list(list(1.0, 2.0), list(3.0, 4.0), list(5.0, 6.0)), null), ll.eye(2, null)));
    check_eq("multi_dot", string(chain.to_list()), "[[22.0, 28.0], [49.0, 64.0]]");
    check_eq("einsum multi 3 ops", string(ll.einsum_multi("ij,jk,kl->il", list(m2, n2, ll.eye(2, null))).to_list()), "[[19.0, 22.0], [43.0, 50.0]]");
    check_eq("einsum diagonal", string(ll.einsum_multi("ii->i", list(m2)).to_list()), "[1.0, 4.0]");
    check_eq("einsum_path size", string(len(ll.einsum_path(list(m2, n2, ll.eye(2, null))))), "4");

    // ---- phase 9: fft ----
    let grid = ll.array(list(list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0)), null);
    let F = ll.fftn(grid, null);
    check_eq("fftn shape", ll.shape_str(F.shape), "(2, 3, 2)");
    check_close("fftn dc", F.data[0], 21.0);
    check_close("fftn re(0,1)", F.data[2], -3.0);
    check_close("fftn im(0,1)", F.data[3], 1.7320508);
    let back = ll.ifftn(F, null);
    check_close("ifftn roundtrip", back.data[8], 5.0);
    let rf = ll.rfftn(grid, null);
    check_eq("rfftn shape", ll.shape_str(rf.shape), "(2, 2, 2)");
    let roundtrip = ll.irfftn(rf, list(2, 3), null);
    check_close("irfftn roundtrip", roundtrip.data[4], 5.0);
    check_eq("hfft", string(ll.hfft(ll.array(list(1.0, 2.0, 3.0), null), 4).to_list()), "[8.0, -2.0, 0.0, -2.0]");
    check_eq("fftfreq", string(ll.fftfreq(5, 1.0).to_list()), "[0.0, 0.2, 0.4, -0.4, -0.2]");
    check_eq("rfftfreq", string(ll.rfftfreq(4, 1.0).to_list()), "[0.0, 0.25, 0.5]");

    // ---- phase 10: polynomials ----
    let p = ll.array(list(1.0, 0.0, -1.0), null);
    let q = ll.array(list(1.0, 1.0), null);
    check_eq("polyadd", string(ll.polyadd(p, q).to_list()), "[1.0, 1.0, 0.0]");
    check_eq("polysub", string(ll.polysub(p, q).to_list()), "[1.0, -1.0, -2.0]");
    check_eq("polymul", string(ll.polymul(p, q).to_list()), "[1.0, 1.0, -1.0, -1.0]");
    let dv = ll.polydiv(p, q);
    check_eq("polydiv quotient", string(dv["quotient"].to_list()), "[1.0, -1.0]");
    check_eq("polydiv remainder", string(dv["remainder"].to_list()), "[0.0]");
    check_eq("polypow", string(ll.polypow(q, 2).to_list()), "[1.0, 2.0, 1.0]");
    check_eq("deriv", string(ll.deriv(p, 1).to_list()), "[2.0, 0.0]");
    check_eq("integ", string(ll.integ(ll.array(list(2.0, 1.0), null), 1, 0.0).to_list()), "[1.0, 1.0, 0.0]");
    check_eq("polycompanion", string(ll.polycompanion(p).to_list()), "[[0.0, 1.0], [1.0, 0.0]]");
    check_eq("polyfromroots", string(ll.polyfromroots(list(1.0, -1.0)).to_list()), "[1.0, 0.0, -1.0]");
    check_eq("polytrim", string(ll.polytrim(ll.array(list(0.0, 0.0, 3.0, 1.0), null)).to_list()), "[3.0, 1.0]");

    // ---- phase 11: npy / npz / text ----
    try {
        dir_create("build/tmp");
    } catch (_e) {
        let ignored = 0;
    }
    let sample = ll.array(list(list(1.5, -2.25, 3.0), list(-4.0, 5.125, 6.0)), null);
    ll.save("build/tmp/selftest_npy.npy", sample);
    let loaded = ll.load("build/tmp/selftest_npy.npy").unwrap();
    check_eq("npy roundtrip", string(loaded.to_list()), "[[1.5, -2.25, 3.0], [-4.0, 5.125, 6.0]]");
    check_eq("npy dtype", ll.dtype_of(loaded), "float64");
    let cube = ll.arange(0, 8, 1).reshape(list(2, 2, 2));
    ll.save("build/tmp/selftest_cube.npy", cube);
    check_eq("npy 3d shape", ll.shape_str(ll.load("build/tmp/selftest_cube.npy").unwrap().shape), "(2, 2, 2)");
    let u8 = ll.astype(ll.array(list(1, 200, 255), null), "uint8");
    ll.save("build/tmp/selftest_u8.npy", u8);
    check_eq("npy uint8 dtype", ll.dtype_of(ll.load("build/tmp/selftest_u8.npy").unwrap()), "uint8");
    ll.savez("build/tmp/selftest.npz", map("x", sample, "y", u8));
    let archive = ll.load_npz("build/tmp/selftest.npz").unwrap();
    check_eq("npz keys", string(len(archive.keys())), "2");
    check_eq("npz member", string(archive["x"].to_list()), "[[1.5, -2.25, 3.0], [-4.0, 5.125, 6.0]]");
    ll.savetxt("build/tmp/selftest.txt", sample, "%.3f", " ");
    let txt = ll.loadtxt("build/tmp/selftest.txt", null, 0, "float64");
    check_eq("savetxt/loadtxt roundtrip", string(txt.to_list()), "[[1.5, -2.25, 3.0], [-4.0, 5.125, 6.0]]");
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

fn main() {
    let argv = args();
    let cmd = "demo";
    if len(argv) > 0 {
        cmd = string(argv[0]);
    }
    if cmd == "version" {
        cmd_version();
        return 0;
    }
    if cmd == "help" {
        if cmd == "version" {
            return 0;
        }
        cmd_help();
        return 0;
    }
    if cmd == "selftest" {
        cmd_selftest();
        return 0;
    }
    if cmd == "bench" {
        cmd_bench();
        return 0;
    }
    if cmd == "demo" {
        cmd_demo();
        return 0;
    }
    println("unknown command: " + cmd + " (try `landlord help`)");
    return 2;
}
