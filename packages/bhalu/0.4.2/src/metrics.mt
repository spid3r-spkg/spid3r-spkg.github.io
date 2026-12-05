// metrics.mt — evaluation metrics for classification, regression and
// clustering.
//
// Every function accepts NDArrays or plain lists. Class labels are numeric;
// use `preprocessing.LabelEncoder` to map strings to codes.
//
// Naming follows scikit-learn: `accuracy_score`, `f1_score`, `roc_auc_score`,
// `mean_squared_error`, `silhouette_score`, ... plus short aliases
// (`accuracy`, `mse`, ...) for interactive use.

import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "utils" as u;
import "core" as core;

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Labels of an array-like as a plain float list.
public fn labels_of(y, who: string) -> list {
    let a = core.to_1d(y, who);
    let out = list();
    let i = 0;
    while i < len(a.data) {
        out.push(ll.to_float_safe(a.data[i]));
        i += 1;
    }
    return out;
}

/// Pair of label lists with a length check.
public fn label_pair(who: string, y_true, y_pred) -> map {
    let a = labels_of(y_true, who);
    let b = labels_of(y_pred, who);
    if len(a) != len(b) {
        throw who + ": y_true has " + string(len(a)) + " entries, y_pred has " + string(len(b));
    }
    if len(a) == 0 {
        throw who + ": empty input";
    }
    return map("a", a, "b", b);
}

/// Confusion matrix as a list-of-lists of counts, given an explicit label set.
public fn confusion_table(a: list, b: list, classes: list) -> list {
    let k = len(classes);
    let idx = u.build_class_index(classes);
    let table = list();
    let i = 0;
    while i < k * k {
        table.push(0.0);
        i += 1;
    }
    let n = len(a);
    let t = 0;
    while t < n {
        let r = u.class_index_of(idx, a[t]);
        let c = u.class_index_of(idx, b[t]);
        table[r * k + c] += 1.0;
        t += 1;
    }
    return table;
}

/// Union of the labels present in both vectors, sorted ascending.
public fn labels_union(a: list, b: list) -> list {
    let all = list();
    let i = 0;
    while i < len(a) {
        all.push(a[i]);
        i += 1;
    }
    let j = 0;
    while j < len(b) {
        all.push(b[j]);
        j += 1;
    }
    return u.unique_floats(all);
}

// ---------------------------------------------------------------------------
// classification: confusion matrix & basic counts
// ---------------------------------------------------------------------------

/// Confusion matrix. Rows are true labels, columns predicted labels.
/// `labels` fixes the class order; when null it is inferred from the data.
public fn confusion_matrix(y_true, y_pred, labels = null) {
    let p = label_pair("confusion_matrix", y_true, y_pred);
    let classes = labels;
    if classes == null {
        classes = labels_union(p["a"], p["b"]);
    }
    let k = len(classes);
    let table = confusion_table(p["a"], p["b"], classes);
    return new NDArray(list(k, k), table, "float");
}

/// Sorted class labels present in y_true.
public fn unique_labels(y) -> list {
    return u.unique_floats(labels_of(y, "unique_labels"));
}

/// Per-class true positives, false positives, false negatives, support.
public fn per_class_counts(y_true, y_pred, labels = null) -> map {
    let p = label_pair("per_class_counts", y_true, y_pred);
    let classes = labels;
    if classes == null {
        classes = labels_union(p["a"], p["b"]);
    }
    let k = len(classes);
    let table = confusion_table(p["a"], p["b"], classes);
    let tp = list();
    let fp = list();
    let fn_ = list();
    let support = list();
    let c = 0;
    while c < k {
        tp.push(table[c * k + c]);
        let col_sum = 0.0;
        let row_sum = 0.0;
        let r = 0;
        while r < k {
            col_sum += table[r * k + c];
            row_sum += table[c * k + r];
            r += 1;
        }
        fp.push(col_sum - table[c * k + c]);
        fn_.push(row_sum - table[c * k + c]);
        support.push(row_sum);
        c += 1;
    }
    return map("labels", classes, "tp", tp, "fp", fp, "fn", fn_, "support", support, "table", table);
}

/// Fraction of correct predictions.
public fn accuracy_score(y_true, y_pred) -> float {
    let p = label_pair("accuracy_score", y_true, y_pred);
    let ok = 0;
    let i = 0;
    while i < len(p["a"]) {
        if p["a"][i] == p["b"][i] {
            ok += 1;
        }
        i += 1;
    }
    return u.safe_div(float(ok), float(len(p["a"])));
}

public fn accuracy(y_true, y_pred) -> float {
    return accuracy_score(y_true, y_pred);
}

/// 1 - accuracy.
public fn zero_one_loss(y_true, y_pred) -> float {
    return 1.0 - accuracy_score(y_true, y_pred);
}

/// Accuracy re-weighted so that each class contributes equally.
public fn balanced_accuracy_score(y_true, y_pred) -> float {
    let counts = per_class_counts(y_true, y_pred);
    let tp = counts["tp"];
    let support = counts["support"];
    let total = 0.0;
    let k = 0;
    let c = 0;
    while c < len(tp) {
        if support[c] > 0.0 {
            total += tp[c] / support[c];
            k += 1;
        }
        c += 1;
    }
    return u.safe_div(total, float(k));
}

public fn balanced_accuracy(y_true, y_pred) -> float {
    return balanced_accuracy_score(y_true, y_pred);
}

/// Sensitivity == recall of the positive class.
public fn sensitivity_score(y_true, y_pred, pos_label: float = 1.0) -> float {
    return recall_score(y_true, y_pred, "binary", pos_label);
}

/// Specificity = TN / (TN + FP) for the given positive label.
public fn specificity_score(y_true, y_pred, pos_label: float = 1.0) -> float {
    let p = label_pair("specificity_score", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let tn = 0.0;
    let fp = 0.0;
    let i = 0;
    while i < len(a) {
        if a[i] != pos_label {
            if b[i] != pos_label {
                tn += 1.0;
            } else {
                fp += 1.0;
            }
        }
        i += 1;
    }
    if tn + fp == 0.0 {
        return 0.0;
    }
    return tn / (tn + fp);
}

// ---------------------------------------------------------------------------
// classification: precision / recall / F-scores
// ---------------------------------------------------------------------------

/// Precision with sklearn-compatible averaging.
/// `average` is "binary", "micro", "macro", "weighted" or "samples"; the
/// last one needs a 2-D binary indicator matrix (samples x labels).
public fn precision_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0) -> float {
    return prf_score("precision_score", y_true, y_pred, average, pos_label, 1.0);
}

/// Recall with sklearn-compatible averaging.
public fn recall_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0) -> float {
    return prf_score("recall_score", y_true, y_pred, average, pos_label, 1.0);
}

/// F1 = harmonic mean of precision and recall.
public fn f1_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0) -> float {
    return prf_score("f1_score", y_true, y_pred, average, pos_label, 1.0);
}

/// F-beta: beta > 1 weights recall, beta < 1 weights precision.
public fn fbeta_score(y_true, y_pred, beta: float = 1.0, average: string = "binary", pos_label: float = 1.0) -> float {
    return prf_score("fbeta_score", y_true, y_pred, average, pos_label, beta);
}

/// True when `y` is a 2-D binary indicator matrix rather than a 1-D label
/// vector. A (n, 1) NDArray keeps the historical single-label path; wider
/// arrays and nested row lists use the multilabel path.
fn is_indicator(y) -> bool {
    if ll.is_array(y) {
        if len(y.shape) == 1 {
            return false;
        }
        if len(y.shape) == 2 and y.shape[1] == 1 {
            return false;
        }
        return true;
    }
    if type_of(y) == "list" {
        return core.is_row_list(y);
    }
    return false;
}

/// Convert to a validated 2-D indicator matrix, with a clear message for
/// ragged row lists and empty / wrong-shaped input.
fn indicator_matrix(who: string, y) {
    if type_of(y) == "list" {
        if len(y) == 0 {
            throw who + ": empty indicator matrix";
        }
        let w = len(y[0]);
        let i = 1;
        while i < len(y) {
            if type_of(y[i]) != "list" {
                throw who + ": expected a 2-D indicator matrix (list of equal-length rows)";
            }
            if len(y[i]) != w {
                throw who + ": ragged indicator matrix (row 0 has " + string(w) +
                      " columns, row " + string(i) + " has " + string(len(y[i])) + ")";
            }
            i += 1;
        }
    }
    let a = core.to_2d(y, who);
    if a.shape[0] == 0 or a.shape[1] == 0 {
        throw who + ": indicator matrix must be non-empty";
    }
    return a;
}

/// Shared entry point for the 1-D and 2-D paths of precision / recall / F.
fn prf_pair(who: string, y_true, y_pred) -> map {
    let t2 = is_indicator(y_true);
    let p2 = is_indicator(y_pred);
    if t2 != p2 {
        throw who + ": y_true and y_pred must both be 1-D label vectors or both be 2-D indicator matrices";
    }
    if t2 {
        let A = indicator_matrix(who + ": y_true", y_true);
        let B = indicator_matrix(who + ": y_pred", y_pred);
        if A.shape[0] != B.shape[0] or A.shape[1] != B.shape[1] {
            throw who + ": shape mismatch — y_true is " + ll.shape_str(A.shape) +
                  ", y_pred is " + ll.shape_str(B.shape);
        }
        return map("matrix", true, "A", A, "B", B);
    }
    return map("matrix", false, "counts", per_class_counts(y_true, y_pred));
}

fn prf_score(who: string, y_true, y_pred, average: string, pos_label: float, beta: float) -> float {
    // `who` selects the sufficient statistic; all three public functions were
    // previously identical (each returned F1). Keep `beta` for fbeta_score.
    let kind = "fbeta";
    if who == "precision_score" {
        kind = "precision";
    }
    if who == "recall_score" {
        kind = "recall";
    }
    let b2 = beta * beta;
    let pair = prf_pair(who, y_true, y_pred);

    if pair["matrix"] {
        return prf_matrix_score(who, pair["A"], pair["B"], average, b2, kind);
    }
    if average == "samples" {
        throw who + ": average='samples' requires a 2-D binary indicator matrix";
    }

    let counts = pair["counts"];
    let labels = counts["labels"];
    let tp = counts["tp"];
    let fp = counts["fp"];
    let fn_ = counts["fn"];
    let support = counts["support"];
    let k = len(labels);

    if average == "binary" {
        let target = pos_label;
        let c = 0;
        while c < k {
            if labels[c] == target {
                return prf_of(tp[c], fp[c], fn_[c], b2, kind);
            }
            c += 1;
        }
        throw who + ": pos_label " + string(target) + " is not present in the data";
    }
    if average == "micro" {
        let stp = 0.0;
        let sfp = 0.0;
        let sfn = 0.0;
        let c = 0;
        while c < k {
            stp += tp[c];
            sfp += fp[c];
            sfn += fn_[c];
            c += 1;
        }
        return prf_of(stp, sfp, sfn, b2, kind);
    }
    if average == "macro" {
        let s = 0.0;
        let used = 0;
        let c = 0;
        while c < k {
            if support[c] > 0.0 {
                s += prf_of(tp[c], fp[c], fn_[c], b2, kind);
                used += 1;
            }
            c += 1;
        }
        return u.safe_div(s, float(used));
    }
    if average == "weighted" {
        let s = 0.0;
        let total = 0.0;
        let c = 0;
        while c < k {
            s += support[c] * prf_of(tp[c], fp[c], fn_[c], b2, kind);
            total += support[c];
            c += 1;
        }
        return u.safe_div(s, total);
    }
    throw who + ": unknown average '" + average + "' (use binary/micro/macro/weighted/samples)";
}

/// Multilabel indicator averaging. Columns are labels, rows are samples:
/// macro/weighted pool per column, samples pools per row, and micro pools
/// every cell. Zero-division is 0, matching sklearn's zero_division=0.
fn prf_matrix_score(who: string, A, B, average: string, b2: float, kind: string) -> float {
    let n = A.shape[0];
    let d = A.shape[1];

    if average == "binary" {
        throw who + ": average='binary' is not valid for a 2-D indicator matrix (use micro, macro, weighted or samples)";
    }
    if average != "micro" and average != "macro" and average != "weighted" and average != "samples" {
        throw who + ": unknown average '" + average + "' (use binary/micro/macro/weighted/samples)";
    }

    let col_tp = list();
    let col_pred = list();
    let col_true = list();
    let row_tp = list();
    let row_pred = list();
    let row_true = list();
    let c = 0;
    while c < d {
        col_tp.push(0.0);
        col_pred.push(0.0);
        col_true.push(0.0);
        c += 1;
    }
    let r = 0;
    while r < n {
        row_tp.push(0.0);
        row_pred.push(0.0);
        row_true.push(0.0);
        r += 1;
    }
    let all_tp = 0.0;
    let all_pred = 0.0;
    let all_true = 0.0;
    r = 0;
    while r < n {
        c = 0;
        while c < d {
            let a = A.data[r * d + c] != 0.0;
            let b = B.data[r * d + c] != 0.0;
            if a and b {
                col_tp[c] += 1.0;
                row_tp[r] += 1.0;
                all_tp += 1.0;
            }
            if b {
                col_pred[c] += 1.0;
                row_pred[r] += 1.0;
                all_pred += 1.0;
            }
            if a {
                col_true[c] += 1.0;
                row_true[r] += 1.0;
                all_true += 1.0;
            }
            c += 1;
        }
        r += 1;
    }

    if average == "micro" {
        return prf_of(all_tp, all_pred - all_tp, all_true - all_tp, b2, kind);
    }
    if average == "samples" {
        let s = 0.0;
        r = 0;
        while r < n {
            s += prf_of(row_tp[r], row_pred[r] - row_tp[r], row_true[r] - row_tp[r], b2, kind);
            r += 1;
        }
        return u.safe_div(s, float(n));
    }
    // macro: mean over every column, including zero-support columns (0).
    // weighted: support = number of true labels in the column.
    let s = 0.0;
    let total = 0.0;
    c = 0;
    while c < d {
        let score = prf_of(col_tp[c], col_pred[c] - col_tp[c], col_true[c] - col_tp[c], b2, kind);
        if average == "macro" {
            s += score;
        } else {
            s += col_true[c] * score;
            total += col_true[c];
        }
        c += 1;
    }
    if average == "macro" {
        return u.safe_div(s, float(d));
    }
    return u.safe_div(s, total);
}

/// Select precision, recall or F-beta from one set of sufficient statistics.
/// u.safe_div gives 0 on a 0/0 division, i.e. sklearn zero_division=0.
fn prf_of(tp: float, fp: float, fn_: float, b2: float, kind: string) -> float {
    if kind == "precision" {
        return u.safe_div(tp, tp + fp);
    }
    if kind == "recall" {
        return u.safe_div(tp, tp + fn_);
    }
    return fbeta_of(tp, fp, fn_, b2, kind);
}

fn fbeta_of(tp: float, fp: float, fn_: float, b2: float, who: string) -> float {
    let _ = who;
    let prec = u.safe_div(tp, tp + fp);
    let rec = u.safe_div(tp, tp + fn_);
    if prec + rec == 0.0 {
        return 0.0;
    }
    return (1.0 + b2) * prec * rec / (b2 * prec + rec);
}

/// Per-class precision / recall / f1 / support, plus the macro and weighted
/// averages — the structured form of `classification_report`.
public fn classification_metrics(y_true, y_pred, labels = null) -> map {
    let counts = per_class_counts(y_true, y_pred, labels);
    let labels2 = counts["labels"];
    let tp = counts["tp"];
    let fp = counts["fp"];
    let fn_ = counts["fn"];
    let support = counts["support"];
    let prec = list();
    let rec = list();
    let f1 = list();
    let k = 0;
    while k < len(labels2) {
        prec.push(u.safe_div(tp[k], tp[k] + fp[k]));
        rec.push(u.safe_div(tp[k], tp[k] + fn_[k]));
        f1.push(fbeta_of(tp[k], fp[k], fn_[k], 1.0, "classification_metrics"));
        k += 1;
    }
    return map(
        "labels", labels2,
        "precision", prec,
        "recall", rec,
        "f1", f1,
        "support", support,
        "macro_precision", precision_score(y_true, y_pred, "macro"),
        "macro_recall", recall_score(y_true, y_pred, "macro"),
        "macro_f1", f1_score(y_true, y_pred, "macro"),
        "weighted_f1", f1_score(y_true, y_pred, "weighted"),
        "accuracy", accuracy_score(y_true, y_pred)
    );
}

/// Human readable report string.
public fn classification_report(y_true, y_pred, labels = null) -> string {
    let m = classification_metrics(y_true, y_pred, labels);
    let out = "";
    out += "              precision    recall  f1-score   support\n\n";
    let i = 0;
    while i < len(m["labels"]) {
        let name = ll.fmt_val(m["labels"][i]);
        out += ll.pad_r(name, 14) + "   " + ll.pad_l(ll.g6(m["precision"][i]), 7) + "  " +
            ll.pad_l(ll.g6(m["recall"][i]), 7) + "  " + ll.pad_l(ll.g6(m["f1"][i]), 7) + "  " +
            ll.pad_l(ll.fmt_val(m["support"][i]), 8) + "\n";
        i += 1;
    }
    out += "\n";
    out += "macro avg     " + ll.pad_l(ll.g6(m["macro_precision"]), 7) + "  " +
        ll.pad_l(ll.g6(m["macro_recall"]), 7) + "  " + ll.pad_l(ll.g6(m["macro_f1"]), 7) + "\n";
    out += "accuracy      " + ll.pad_l(ll.g6(m["accuracy"]), 33) + "\n";
    return out;
}

// ---------------------------------------------------------------------------
// classification: probabilistic metrics
// ---------------------------------------------------------------------------

/// Matthews correlation coefficient, in [-1, 1].
public fn matthews_corrcoef(y_true, y_pred) -> float {
    let counts = per_class_counts(y_true, y_pred);
    let k = len(counts["labels"]);
    let tp = counts["tp"];
    let _fp = counts["fp"];
    let _fn_ = counts["fn"];
    if k == 2 {
        // table layout: [[tn, fp], [fn, tp]]
        let t = counts["table"];
        let TN = t[0];
        let FP = t[1];
        let FN = t[2];
        let TP = t[3];
        let num = TP * TN - FP * FN;
        let den = sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN));
        if den == 0.0 {
            return 0.0;
        }
        return num / den;
    }
    // Multiclass generalisation (Gorodkin's R_k statistic):
    //
    //   MCC = (N * trace - sum_k row_k * col_k)
    //         / sqrt((N^2 - sum_k row_k^2) * (N^2 - sum_k col_k^2))
    //
    // where row_k / col_k are the true / predicted totals of class k.  Using
    // the binary formula on flattened labels silently returns 0 for a perfect
    // classifier, so the general form is required here.
    let table = counts["table"];
    let rows = list();
    let cols = list();
    let c = 0;
    while c < k {
        rows.push(0.0);
        cols.push(0.0);
        c += 1;
    }
    let trace = 0.0;
    c = 0;
    while c < k {
        trace += tp[c];
        c += 1;
    }
    let r = 0;
    while r < k {
        let cc = 0;
        while cc < k {
            let v = table[r * k + cc];
            rows[r] += v;
            cols[cc] += v;
            cc += 1;
        }
        r += 1;
    }
    let N = 0.0;
    r = 0;
    while r < k {
        N += rows[r];
        r += 1;
    }
    let dot = 0.0;
    let row2 = 0.0;
    let col2 = 0.0;
    r = 0;
    while r < k {
        dot += rows[r] * cols[r];
        row2 += rows[r] * rows[r];
        col2 += cols[r] * cols[r];
        r += 1;
    }
    let den = sqrt((N * N - row2) * (N * N - col2));
    if den == 0.0 {
        return 0.0;
    }
    return (trace * N - dot) / den;
}

public fn mcc(y_true, y_pred) -> float {
    return matthews_corrcoef(y_true, y_pred);
}

/// Cohen's kappa: agreement corrected for chance.
public fn cohen_kappa_score(y_true, y_pred, weights: string = "none") -> float {
    let _ = weights;
    let counts = per_class_counts(y_true, y_pred);
    let t = counts["table"];
    let k = len(counts["labels"]);
    let n = 0.0;
    let r = 0;
    while r < k {
        let c = 0;
        while c < k {
            n += t[r * k + c];
            c += 1;
        }
        r += 1;
    }
    if n == 0.0 {
        return 0.0;
    }
    let po = 0.0;
    let pe = 0.0;
    let i = 0;
    while i < k {
        po += t[i * k + i];
        let row = 0.0;
        let col = 0.0;
        let j = 0;
        while j < k {
            row += t[i * k + j];
            col += t[j * k + i];
            j += 1;
        }
        pe += row * col;
        i += 1;
    }
    po = po / n;
    pe = u.safe_div(pe, n * n);
    if pe == 1.0 {
        return 1.0;
    }
    return (po - pe) / (1.0 - pe);
}

public fn kappa(y_true, y_pred) -> float {
    return cohen_kappa_score(y_true, y_pred);
}

/// Build (y_true, score) pairs sorted by descending score, ties broken by
/// ascending index for determinism.
fn sorted_by_score(a: list, s: list) {
    let order = u.argsort_floats(s, true);
    let out_a = list();
    let out_s = list();
    let i = 0;
    while i < len(order) {
        out_a.push(a[order[i]]);
        out_s.push(s[order[i]]);
        i += 1;
    }
    return map("a", out_a, "s", out_s);
}

/// ROC AUC via the rank (Mann-Whitney) formula. Binary only.
/// `pos_label` selects which class counts as positive.
public fn roc_auc_binary(y_true, y_score, pos_label: float = 1.0) -> float {
    let p = label_pair("roc_auc_score", y_true, y_score);
    let a = p["a"];
    let s = p["b"];
    let n = len(a);
    let n_pos = 0.0;
    let n_neg = 0.0;
    let i = 0;
    while i < n {
        if a[i] == pos_label {
            n_pos += 1.0;
        } else {
            n_neg += 1.0;
        }
        i += 1;
    }
    if n_pos == 0.0 or n_neg == 0.0 {
        throw "roc_auc_score: need both classes present (pos_label=" + string(pos_label) + ")";
    }
    // average ranks, ties share the mean rank
    let order = u.argsort_floats(s, false);
    let ranks = list();
    let r = 0;
    while r < n {
        ranks.push(0.0);
        r += 1;
    }
    let pos = 0;
    while pos < n {
        let end = pos;
        while end + 1 < n and s[order[end + 1]] == s[order[pos]] {
            end += 1;
        }
        let avg_rank = (float(pos) + float(end)) / 2.0 + 1.0;
        let t = pos;
        while t <= end {
            ranks[order[t]] = avg_rank;
            t += 1;
        }
        pos = end + 1;
    }
    let sum_pos_ranks = 0.0;
    let j = 0;
    while j < n {
        if a[j] == pos_label {
            sum_pos_ranks += ranks[j];
        }
        j += 1;
    }
    let auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg);
    return auc;
}

/// ROC AUC for binary (1-D scores) or multiclass (2-D scores) problems.
/// Multiclass uses one-vs-rest; `average` is "macro" or "weighted".
public fn roc_auc_score(y_true, y_score, average: string = "macro") {
    let p = label_pair("roc_auc_score", y_true, y_score);
    let a = p["a"];
    let S = core.to_proba(y_score, "roc_auc_score");
    if len(S.shape) == 1 {
        return roc_auc_binary(y_true, S);
    }
    if len(S.shape) != 2 {
        throw "roc_auc_score: y_score must be 1-D or 2-D";
    }
    if S.shape[0] != len(a) {
        throw "roc_auc_score: y_score has " + string(S.shape[0]) + " rows, y_true has " + string(len(a));
    }
    let k = S.shape[1];
    let classes = u.unique_floats(a);
    if k != len(classes) {
        throw "roc_auc_score: y_score has " + string(k) + " columns but there are " + string(len(classes)) + " classes";
    }
    let aucs = list();
    let weights = list();
    let c = 0;
    while c < k {
        let col = list();
        let i = 0;
        while i < len(a) {
            col.push(S.data[i * k + c]);
            i += 1;
        }
        aucs.push(roc_auc_binary(y_true, col, classes[c]));
        let cnt = 0.0;
        let j = 0;
        while j < len(a) {
            if a[j] == classes[c] {
                cnt += 1.0;
            }
            j += 1;
        }
        weights.push(cnt);
        c += 1;
    }
    if average == "weighted" {
        let s = 0.0;
        let t = 0.0;
        let i2 = 0;
        while i2 < k {
            s += aucs[i2] * weights[i2];
            t += weights[i2];
            i2 += 1;
        }
        return u.safe_div(s, t);
    }
    let s2 = 0.0;
    let i3 = 0;
    while i3 < k {
        s2 += aucs[i3];
        i3 += 1;
    }
    return s2 / float(k);
}

public fn auc(y_true, y_score) {
    return roc_auc_score(y_true, y_score);
}

/// ROC curve: false positive rate, true positive rate and thresholds.
public fn roc_curve(y_true, y_score, pos_label: float = 1.0) -> map {
    let p = label_pair("roc_curve", y_true, y_score);
    let a = p["a"];
    let s = p["b"];
    let ord = sorted_by_score(a, s);
    let sa = ord["a"];
    let ss = ord["s"];
    let n = len(a);
    let n_pos = 0.0;
    let n_neg = 0.0;
    let i = 0;
    while i < n {
        if a[i] == pos_label {
            n_pos += 1.0;
        } else {
            n_neg += 1.0;
        }
        i += 1;
    }
    let fpr = list(0.0);
    let tpr = list(0.0);
    let thr = list(inf());
    let tp = 0.0;
    let fp = 0.0;
    let j = 0;
    while j < n {
        if sa[j] == pos_label {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        if j + 1 >= n or ss[j + 1] != ss[j] {
            fpr.push(u.safe_div(fp, n_neg));
            tpr.push(u.safe_div(tp, n_pos));
            thr.push(ss[j]);
        }
        j += 1;
    }
    return map("fpr", fpr, "tpr", tpr, "thresholds", thr);
}

/// Precision-recall curve.
public fn precision_recall_curve(y_true, y_score, pos_label: float = 1.0) -> map {
    let p = label_pair("precision_recall_curve", y_true, y_score);
    let a = p["a"];
    let s = p["b"];
    let ord = sorted_by_score(a, s);
    let sa = ord["a"];
    let ss = ord["s"];
    let n = len(a);
    let n_pos = 0.0;
    let i = 0;
    while i < n {
        if a[i] == pos_label {
            n_pos += 1.0;
        }
        i += 1;
    }
    let prec = list();
    let rec = list();
    let thr = list();
    let tp = 0.0;
    let fp = 0.0;
    let j = 0;
    while j < n {
        if sa[j] == pos_label {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        if j + 1 >= n or ss[j + 1] != ss[j] {
            prec.push(u.safe_div(tp, tp + fp));
            rec.push(u.safe_div(tp, n_pos));
            thr.push(ss[j]);
        }
        j += 1;
    }
    return map("precision", prec, "recall", rec, "thresholds", thr);
}

/// Area under the precision-recall curve (step-wise, average precision).
public fn average_precision_score(y_true, y_score, pos_label: float = 1.0) -> float {
    let c = precision_recall_curve(y_true, y_score, pos_label);
    let prec = c["precision"];
    let rec = c["recall"];
    let ap = 0.0;
    let i = 0;
    let prev_rec = 0.0;
    while i < len(prec) {
        ap += prec[i] * (rec[i] - prev_rec);
        prev_rec = rec[i];
        i += 1;
    }
    return ap;
}

public fn pr_auc(y_true, y_score) -> float {
    return average_precision_score(y_true, y_score);
}

/// Log loss (cross entropy). y_prob is 1-D for binary or 2-D for multiclass.
public fn log_loss(y_true, y_prob) -> float {
    let a = labels_of(y_true, "log_loss");
    let P = core.to_proba(y_prob, "log_loss");
    let n = len(a);
    if len(P.shape) == 1 {
        if P.shape[0] != n {
            throw "log_loss: y_prob has " + string(P.shape[0]) + " entries, y_true has " + string(n);
        }
        let s = 0.0;
        let i = 0;
        while i < n {
            let p = u.clip_prob(P.data[i]);
            if a[i] == 1.0 {
                s -= ln(p);
            } else {
                s -= ln(1.0 - p);
            }
            i += 1;
        }
        return s / float(n);
    }
    let k = P.shape[1];
    if P.shape[0] != n {
        throw "log_loss: y_prob has " + string(P.shape[0]) + " rows, y_true has " + string(n);
    }
    let classes = u.unique_floats(a);
    let idx = u.build_class_index(classes);
    let s2 = 0.0;
    let i2 = 0;
    while i2 < n {
        let c = u.class_index_of(idx, a[i2]);
        if c >= k {
            throw "log_loss: class index " + string(c) + " exceeds " + string(k) + " probability columns";
        }
        s2 -= ln(u.clip_prob(P.data[i2 * k + c]));
        i2 += 1;
    }
    return s2 / float(n);
}

public fn cross_entropy(y_true, y_prob) -> float {
    return log_loss(y_true, y_prob);
}

/// Brier score (mean squared error of probabilities).
public fn brier_score_loss(y_true, y_prob, pos_label: float = 1.0) -> float {
    let p = label_pair("brier_score_loss", y_true, y_prob);
    let a = p["a"];
    let s = p["b"];
    let acc = 0.0;
    let i = 0;
    while i < len(a) {
        let t = 0.0;
        if a[i] == pos_label {
            t = 1.0;
        }
        let d = t - s[i];
        acc += d * d;
        i += 1;
    }
    return acc / float(len(a));
}

/// Top-k accuracy: a prediction counts as correct when the true label is
/// among the k highest-scoring classes.
public fn top_k_accuracy_score(y_true, scores, k: int = 1, labels = null) -> float {
    let a = labels_of(y_true, "top_k_accuracy_score");
    let S = core.to_proba(scores, "top_k_accuracy_score");
    let n = len(a);
    if len(S.shape) != 2 {
        throw "top_k_accuracy_score: scores must be a 2-D (n_samples, n_classes) matrix";
    }
    if S.shape[0] != n {
        throw "top_k_accuracy_score: scores has " + string(S.shape[0]) + " rows, y_true has " + string(n);
    }
    let ncls = S.shape[1];
    let classes = labels;
    if classes == null {
        classes = u.unique_floats(a);
    }
    if len(classes) != ncls {
        throw "top_k_accuracy_score: " + string(ncls) + " score columns but " + string(len(classes)) + " classes";
    }
    let idx = u.build_class_index(classes);
    let hit = 0;
    let i = 0;
    while i < n {
        let target = u.class_index_of(idx, a[i]);
        let row = list();
        let j = 0;
        while j < ncls {
            row.push(S.data[i * ncls + j]);
            j += 1;
        }
        let order = u.argsort_floats(row, true);
        let found = false;
        let t = 0;
        while t < k and t < ncls {
            if order[t] == target {
                found = true;
            }
            t += 1;
        }
        if found {
            hit += 1;
        }
        i += 1;
    }
    return u.safe_div(float(hit), float(n));
}

// ---------------------------------------------------------------------------
// regression
// ---------------------------------------------------------------------------

public fn mean_absolute_error(y_true, y_pred) -> float {
    let p = label_pair("mean_absolute_error", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        s += abs(a[i] - b[i]);
        i += 1;
    }
    return s / float(len(a));
}

public fn mae(y_true, y_pred) -> float {
    return mean_absolute_error(y_true, y_pred);
}

public fn mean_squared_error(y_true, y_pred) -> float {
    let p = label_pair("mean_squared_error", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    return s / float(len(a));
}

public fn mse(y_true, y_pred) -> float {
    return mean_squared_error(y_true, y_pred);
}

public fn root_mean_squared_error(y_true, y_pred) -> float {
    return sqrt(mean_squared_error(y_true, y_pred));
}

public fn rmse(y_true, y_pred) -> float {
    return root_mean_squared_error(y_true, y_pred);
}

/// R^2 (coefficient of determination).
public fn r2_score(y_true, y_pred) -> float {
    let p = label_pair("r2_score", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let n = len(a);
    let mean = 0.0;
    let i = 0;
    while i < n {
        mean += a[i];
        i += 1;
    }
    mean = mean / float(n);
    let ss_res = 0.0;
    let ss_tot = 0.0;
    let j = 0;
    while j < n {
        let d1 = a[j] - b[j];
        let d2 = a[j] - mean;
        ss_res += d1 * d1;
        ss_tot += d2 * d2;
        j += 1;
    }
    if ss_tot == 0.0 {
        if ss_res == 0.0 {
            return 1.0;
        }
        return 0.0;
    }
    return 1.0 - ss_res / ss_tot;
}

public fn r2(y_true, y_pred) -> float {
    return r2_score(y_true, y_pred);
}

/// Adjusted R^2 penalising the number of predictors.
public fn adjusted_r2_score(y_true, y_pred, n_features: int) -> float {
    let r2v = r2_score(y_true, y_pred);
    let n = len(labels_of(y_true, "adjusted_r2_score"));
    let denom = n - n_features - 1;
    if denom <= 0 {
        return r2v;
    }
    return 1.0 - (1.0 - r2v) * (float(n) - 1.0) / float(denom);
}

/// Mean absolute percentage error, in percent.
public fn mean_absolute_percentage_error(y_true, y_pred) -> float {
    let p = label_pair("mean_absolute_percentage_error", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let s = 0.0;
    let used = 0;
    let i = 0;
    while i < len(a) {
        if a[i] != 0.0 {
            s += abs((a[i] - b[i]) / a[i]);
            used += 1;
        }
        i += 1;
    }
    if used == 0 {
        throw "mean_absolute_percentage_error: every y_true value is zero";
    }
    return 100.0 * s / float(used);
}

public fn mape(y_true, y_pred) -> float {
    return mean_absolute_percentage_error(y_true, y_pred);
}

/// Mean squared logarithmic error.
public fn mean_squared_log_error(y_true, y_pred) -> float {
    let p = label_pair("mean_squared_log_error", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        if a[i] < 0.0 or b[i] < 0.0 {
            throw "mean_squared_log_error: negative values are not allowed";
        }
        let d = u.log1p_stable(a[i]) - u.log1p_stable(b[i]);
        s += d * d;
        i += 1;
    }
    return s / float(len(a));
}

public fn msle(y_true, y_pred) -> float {
    return mean_squared_log_error(y_true, y_pred);
}

/// Median of the absolute errors.
public fn median_absolute_error(y_true, y_pred) -> float {
    let p = label_pair("median_absolute_error", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let d = list();
    let i = 0;
    while i < len(a) {
        d.push(abs(a[i] - b[i]));
        i += 1;
    }
    return median_of(d);
}

public fn medae(y_true, y_pred) -> float {
    return median_absolute_error(y_true, y_pred);
}

/// Median of a list of floats.
public fn median_of(xs: list) -> float {
    let n = len(xs);
    if n == 0 {
        throw "median_of: empty list";
    }
    let s = u.sort_floats(xs);
    if n % 2 == 1 {
        return s[n / 2];
    }
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/// Largest absolute residual.
public fn max_error(y_true, y_pred) -> float {
    let p = label_pair("max_error", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let m = 0.0;
    let i = 0;
    while i < len(a) {
        let d = abs(a[i] - b[i]);
        if d > m {
            m = d;
        }
        i += 1;
    }
    return m;
}

/// Fraction of variance explained: 1 - Var(residual)/Var(y_true).
public fn explained_variance_score(y_true, y_pred) -> float {
    let p = label_pair("explained_variance_score", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let n = len(a);
    let ma = 0.0;
    let mb = 0.0;
    let i = 0;
    while i < n {
        ma += a[i];
        mb += b[i];
        i += 1;
    }
    ma = ma / float(n);
    mb = mb / float(n);
    let num = 0.0;
    let den = 0.0;
    let j = 0;
    while j < n {
        let da = a[j] - ma;
        let db = b[j] - mb;
        num += (da - db) * (da - db);
        den += da * da;
        j += 1;
    }
    if den == 0.0 {
        return 1.0;
    }
    return 1.0 - num / den;
}

/// Mean Poisson deviance — useful for count regression.
public fn mean_poisson_deviance(y_true, y_pred) -> float {
    let p = label_pair("mean_poisson_deviance", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let mu = b[i];
        if mu <= 0.0 {
            throw "mean_poisson_deviance: y_pred must be strictly positive";
        }
        if a[i] < 0.0 {
            throw "mean_poisson_deviance: y_true must be non-negative";
        }
        let term = 0.0;
        if a[i] > 0.0 {
            term = a[i] * ln(a[i] / mu);
        }
        s += 2.0 * (term - (a[i] - mu));
        i += 1;
    }
    return s / float(len(a));
}

// ---------------------------------------------------------------------------
// clustering
// ---------------------------------------------------------------------------

/// Mean silhouette coefficient over all samples, using Euclidean distance.
public fn silhouette_score(X, labels, metric: string = "euclidean") -> float {
    let Xa = core.check_X("silhouette_score", X);
    let lab = labels_of(labels, "silhouette_score");
    let n = Xa.shape[0];
    if len(lab) != n {
        throw "silhouette_score: labels has " + string(len(lab)) + " entries, X has " + string(n);
    }
    let classes = u.unique_floats(lab);
    let k = len(classes);
    if k < 2 or k >= n {
        throw "silhouette_score: need 2 <= n_clusters < n_samples";
    }
    let D = u.pairwise_distances(Xa, null, metric);
    let acc = 0.0;
    let i = 0;
    while i < n {
        let own = lab[i];
        let own_sum = 0.0;
        let own_cnt = 0;
        let best_mean = inf();
        let c = 0;
        while c < k {
            let sum = 0.0;
            let cnt = 0;
            let j = 0;
            while j < n {
                if lab[j] == classes[c] {
                    if j != i {
                        sum += D.data[i * n + j];
                        cnt += 1;
                    }
                }
                j += 1;
            }
            if classes[c] == own {
                own_sum = sum;
                own_cnt = cnt;
            } else {
                if cnt > 0 {
                    let mean = sum / float(cnt);
                    if mean < best_mean {
                        best_mean = mean;
                    }
                }
            }
            c += 1;
        }
        let a_i = u.safe_div(own_sum, float(own_cnt));
        let b_i = best_mean;
        if a_i == 0.0 and b_i == 0.0 {
            acc += 0.0;
        } else {
            let denom = a_i;
            if b_i > a_i {
                denom = b_i;
            }
            acc += (b_i - a_i) / denom;
        }
        i += 1;
    }
    return acc / float(n);
}

public fn silhouette(X, labels) -> float {
    return silhouette_score(X, labels);
}

/// Silhouette coefficient for every sample.
public fn silhouette_samples(X, labels) -> list {
    let Xa = core.check_X("silhouette_samples", X);
    let lab = labels_of(labels, "silhouette_samples");
    let n = Xa.shape[0];
    let classes = u.unique_floats(lab);
    let k = len(classes);
    let D = u.pairwise_distances(Xa, null, "euclidean");
    let out = list();
    let i = 0;
    while i < n {
        let own = lab[i];
        let own_sum = 0.0;
        let own_cnt = 0;
        let best_mean = inf();
        let c = 0;
        while c < k {
            let sum = 0.0;
            let cnt = 0;
            let j = 0;
            while j < n {
                if lab[j] == classes[c] and j != i {
                    sum += D.data[i * n + j];
                    cnt += 1;
                }
                j += 1;
            }
            if classes[c] == own {
                own_sum = sum;
                own_cnt = cnt;
            } else if cnt > 0 {
                let mean = sum / float(cnt);
                if mean < best_mean {
                    best_mean = mean;
                }
            }
            c += 1;
        }
        let a_i = u.safe_div(own_sum, float(own_cnt));
        let b_i = best_mean;
        let s = 0.0;
        if a_i != 0.0 or b_i != 0.0 {
            let denom = a_i;
            if b_i > a_i {
                denom = b_i;
            }
            s = (b_i - a_i) / denom;
        }
        out.push(s);
        i += 1;
    }
    return out;
}

/// Cluster centroids (n_clusters x n_features) from labels.
public fn cluster_centroids(X, labels) {
    let Xa = core.check_X("cluster_centroids", X);
    let lab = labels_of(labels, "cluster_centroids");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let classes = u.unique_floats(lab);
    let k = len(classes);
    let idx = u.build_class_index(classes);
    let sums = list();
    let counts = list();
    let i = 0;
    while i < k * d {
        sums.push(0.0);
        i += 1;
    }
    let c0 = 0;
    while c0 < k {
        counts.push(0.0);
        c0 += 1;
    }
    let r = 0;
    while r < n {
        let ci = u.class_index_of(idx, lab[r]);
        let base = r * d;
        let j = 0;
        while j < d {
            sums[ci * d + j] += Xa.data[base + j];
            j += 1;
        }
        counts[ci] += 1.0;
        r += 1;
    }
    let out = list();
    let a = 0;
    while a < k {
        let j2 = 0;
        while j2 < d {
            out.push(u.safe_div(sums[a * d + j2], counts[a]));
            j2 += 1;
        }
        a += 1;
    }
    return map("centers", new NDArray(list(k, d), out, "float"), "labels", classes, "counts", counts);
}

/// Davies-Bouldin index (lower is better).
public fn davies_bouldin_score(X, labels) -> float {
    let Xa = core.check_X("davies_bouldin_score", X);
    let lab = labels_of(labels, "davies_bouldin_score");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let cen = cluster_centroids(Xa, lab);
    let centers = cen["centers"];
    let classes = cen["labels"];
    let k = len(classes);
    if k < 2 {
        throw "davies_bouldin_score: need at least two clusters";
    }
    let idx = u.build_class_index(classes);
    // mean distance of each point to its centroid
    let spread = list();
    let i = 0;
    while i < k {
        spread.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < n {
        let ci = u.class_index_of(idx, lab[r]);
        let s = 0.0;
        let j = 0;
        while j < d {
            let dv = Xa.data[r * d + j] - centers.data[ci * d + j];
            s += dv * dv;
            j += 1;
        }
        spread[ci] += sqrt(s);
        r += 1;
    }
    let c0 = 0;
    while c0 < k {
        spread[c0] = u.safe_div(spread[c0], float(cen["counts"][c0]));
        c0 += 1;
    }
    let total = 0.0;
    let a = 0;
    while a < k {
        let worst = 0.0;
        let b = 0;
        while b < k {
            if a != b {
                let dist = 0.0;
                let j2 = 0;
                while j2 < d {
                    let dv = centers.data[a * d + j2] - centers.data[b * d + j2];
                    dist += dv * dv;
                    j2 += 1;
                }
                dist = sqrt(dist);
                if dist > 0.0 {
                    let ratio = (spread[a] + spread[b]) / dist;
                    if ratio > worst {
                        worst = ratio;
                    }
                }
            }
            b += 1;
        }
        total += worst;
        a += 1;
    }
    return total / float(k);
}

/// Calinski-Harabasz index (higher is better).
public fn calinski_harabasz_score(X, labels) -> float {
    let Xa = core.check_X("calinski_harabasz_score", X);
    let lab = labels_of(labels, "calinski_harabasz_score");
    let n = Xa.shape[0];
    let d = Xa.shape[1];
    let cen = cluster_centroids(Xa, lab);
    let centers = cen["centers"];
    let classes = cen["labels"];
    let k = len(classes);
    if k < 2 or n <= k {
        throw "calinski_harabasz_score: need at least two clusters and more samples than clusters";
    }
    let idx = u.build_class_index(classes);
    let global_mean = list();
    let j = 0;
    while j < d {
        global_mean.push(0.0);
        j += 1;
    }
    let i = 0;
    while i < n {
        let c = 0;
        while c < d {
            global_mean[c] += Xa.data[i * d + c];
            c += 1;
        }
        i += 1;
    }
    let c1 = 0;
    while c1 < d {
        global_mean[c1] = global_mean[c1] / float(n);
        c1 += 1;
    }
    let between = 0.0;
    let within = 0.0;
    let c2 = 0;
    while c2 < k {
        let cnt = cen["counts"][c2];
        let s = 0.0;
        let j2 = 0;
        while j2 < d {
            let dv = centers.data[c2 * d + j2] - global_mean[j2];
            s += dv * dv;
            j2 += 1;
        }
        between += cnt * s;
        c2 += 1;
    }
    let r = 0;
    while r < n {
        let ci = u.class_index_of(idx, lab[r]);
        let s2 = 0.0;
        let j3 = 0;
        while j3 < d {
            let dv = Xa.data[r * d + j3] - centers.data[ci * d + j3];
            s2 += dv * dv;
            j3 += 1;
        }
        within += s2;
        r += 1;
    }
    if within == 0.0 {
        return 0.0;
    }
    return (between / float(k - 1)) / (within / float(n - k));
}

/// Rand index between two labellings.
public fn rand_score(labels_true, labels_pred) -> float {
    let p = label_pair("rand_score", labels_true, labels_pred);
    let a = p["a"];
    let b = p["b"];
    let n = len(a);
    let agree = 0.0;
    let total = 0.0;
    let i = 0;
    while i < n {
        let j = i + 1;
        while j < n {
            let same_a = a[i] == a[j];
            let same_b = b[i] == b[j];
            if same_a == same_b {
                agree += 1.0;
            }
            total += 1.0;
            j += 1;
        }
        i += 1;
    }
    return u.safe_div(agree, total);
}

fn comb2(x: float) -> float {
    return x * (x - 1.0) / 2.0;
}

/// Adjusted Rand index (chance corrected).
public fn adjusted_rand_score(labels_true, labels_pred) -> float {
    let p = label_pair("adjusted_rand_score", labels_true, labels_pred);
    let a = p["a"];
    let b = p["b"];
    let n = len(a);
    // contingency
    let ca = u.unique_floats(a);
    let cb = u.unique_floats(b);
    let ia = u.build_class_index(ca);
    let ib = u.build_class_index(cb);
    let ka = len(ca);
    let kb = len(cb);
    let table = list();
    let i = 0;
    while i < ka * kb {
        table.push(0.0);
        i += 1;
    }
    let r = 0;
    while r < n {
        let x = u.class_index_of(ia, a[r]);
        let y = u.class_index_of(ib, b[r]);
        table[x * kb + y] += 1.0;
        r += 1;
    }
    let sum_ij = 0.0;
    let i2 = 0;
    while i2 < ka * kb {
        sum_ij += comb2(table[i2]);
        i2 += 1;
    }
    let sum_a = 0.0;
    let i3 = 0;
    while i3 < ka {
        let s = 0.0;
        let j = 0;
        while j < kb {
            s += table[i3 * kb + j];
            j += 1;
        }
        sum_a += comb2(s);
        i3 += 1;
    }
    let sum_b = 0.0;
    let j2 = 0;
    while j2 < kb {
        let s = 0.0;
        let i4 = 0;
        while i4 < ka {
            s += table[i4 * kb + j2];
            i4 += 1;
        }
        sum_b += comb2(s);
        j2 += 1;
    }
    let total = comb2(float(n));
    if total == 0.0 {
        return 1.0;
    }
    let expected = sum_a * sum_b / total;
    let max_index = 0.5 * (sum_a + sum_b);
    let denom = max_index - expected;
    if denom == 0.0 {
        return 1.0;
    }
    return (sum_ij - expected) / denom;
}

public fn adjusted_rand_index(labels_true, labels_pred) -> float {
    return adjusted_rand_score(labels_true, labels_pred);
}

/// Entropy of a labelling, in nats.
fn entropy_of_labels(labels: list) -> float {
    let n = len(labels);
    let vals = u.unique_floats(labels);
    let idx = u.build_class_index(vals);
    let counts = list();
    let i = 0;
    while i < len(vals) {
        counts.push(0.0);
        i += 1;
    }
    let j = 0;
    while j < n {
        counts[u.class_index_of(idx, labels[j])] += 1.0;
        j += 1;
    }
    let h = 0.0;
    let c = 0;
    while c < len(counts) {
        if counts[c] > 0.0 {
            let pr = counts[c] / float(n);
            h -= pr * ln(pr);
        }
        c += 1;
    }
    return h;
}

/// Joint entropy of two labellings.
fn joint_entropy(a: list, b: list) -> float {
    let n = len(a);
    let keys = map();
    let list_keys = list();
    let i = 0;
    while i < n {
        let k = string(a[i]) + "|" + string(b[i]);
        if keys.has(k) {
            keys[k] = keys[k] + 1;
        } else {
            keys[k] = 1;
            list_keys.push(k);
        }
        i += 1;
    }
    let h = 0.0;
    let j = 0;
    while j < len(list_keys) {
        let cnt = float(keys[list_keys[j]]);
        let pr = cnt / float(n);
        h -= pr * ln(pr);
        j += 1;
    }
    return h;
}

/// Mutual information between two labellings (nats).
public fn mutual_info_score(labels_true, labels_pred) -> float {
    let p = label_pair("mutual_info_score", labels_true, labels_pred);
    let a = p["a"];
    let b = p["b"];
    let ha = entropy_of_labels(a);
    let hb = entropy_of_labels(b);
    let hab = joint_entropy(a, b);
    return ha + hb - hab;
}

/// Normalised mutual information, in [0, 1].
public fn normalized_mutual_info_score(labels_true, labels_pred, average_method: string = "arithmetic") -> float {
    let p = label_pair("normalized_mutual_info_score", labels_true, labels_pred);
    let a = p["a"];
    let b = p["b"];
    let mi = mutual_info_score(a, b);
    let ha = entropy_of_labels(a);
    let hb = entropy_of_labels(b);
    if ha == 0.0 and hb == 0.0 {
        return 1.0;
    }
    let norm = ha + hb;
    if average_method == "geometric" {
        norm = sqrt(ha * hb);
        if norm == 0.0 {
            norm = 1.0;
        }
        return mi / norm;
    }
    if average_method == "min" {
        norm = ha;
        if hb < ha {
            norm = hb;
        }
        if norm == 0.0 {
            norm = 1.0;
        }
        return mi / norm;
    }
    if average_method == "max" {
        norm = ha;
        if hb > ha {
            norm = hb;
        }
        if norm == 0.0 {
            norm = 1.0;
        }
        return mi / norm;
    }
    if norm == 0.0 {
        return 1.0;
    }
    return mi / norm;
}

public fn nmi(labels_true, labels_pred) -> float {
    return normalized_mutual_info_score(labels_true, labels_pred);
}

/// Homogeneity: each cluster contains only members of a single class.
public fn homogeneity_score(labels_true, labels_pred) -> float {
    let p = label_pair("homogeneity_score", labels_true, labels_pred);
    let hc = entropy_of_labels(p["b"]);
    if hc == 0.0 {
        return 1.0;
    }
    let hcb = joint_entropy(p["a"], p["b"]);
    let hc_given_k = hcb - entropy_of_labels(p["a"]);
    if hc == 0.0 {
        return 1.0;
    }
    let v = 1.0 - hc_given_k / hc;
    if v < 0.0 {
        return 0.0;
    }
    return v;
}

/// Completeness: all members of a class are in the same cluster.
public fn completeness_score(labels_true, labels_pred) -> float {
    let p = label_pair("completeness_score", labels_true, labels_pred);
    let hk = entropy_of_labels(p["a"]);
    if hk == 0.0 {
        return 1.0;
    }
    let hcb = joint_entropy(p["a"], p["b"]);
    let hk_given_c = hcb - entropy_of_labels(p["b"]);
    let v = 1.0 - hk_given_c / hk;
    if v < 0.0 {
        return 0.0;
    }
    return v;
}

/// Harmonic mean of homogeneity and completeness.
public fn v_measure_score(labels_true, labels_pred, beta: float = 1.0) -> float {
    let h = homogeneity_score(labels_true, labels_pred);
    let c = completeness_score(labels_true, labels_pred);
    if h + c == 0.0 {
        return 0.0;
    }
    let b2 = beta * beta;
    return (1.0 + b2) * h * c / (b2 * h + c);
}

/// Fowlkes-Mallows index.
public fn fowlkes_mallows_score(labels_true, labels_pred) -> float {
    let p = label_pair("fowlkes_mallows_score", labels_true, labels_pred);
    let a = p["a"];
    let b = p["b"];
    let n = len(a);
    let tk = 0.0;
    let pk = 0.0;
    let tkpk = 0.0;
    let i = 0;
    while i < n {
        let j = i + 1;
        while j < n {
            let sa = a[i] == a[j];
            let sb = b[i] == b[j];
            if sa and sb {
                tkpk += 1.0;
            }
            if sa {
                tk += 1.0;
            }
            if sb {
                pk += 1.0;
            }
            j += 1;
        }
        i += 1;
    }
    if tk == 0.0 or pk == 0.0 {
        return 0.0;
    }
    return tkpk / sqrt(tk * pk);
}

// ---------------------------------------------------------------------------
// multi-output helpers
// ---------------------------------------------------------------------------

/// Accuracy computed independently per output column and averaged.
public fn multioutput_accuracy_score(Y_true, Y_pred) -> float {
    let A = core.to_2d(Y_true, "multioutput_accuracy_score");
    let B = core.to_2d(Y_pred, "multioutput_accuracy_score");
    let d = A.shape[1];
    let n = A.shape[0];
    let acc = 0.0;
    let c = 0;
    while c < d {
        let ok = 0;
        let i = 0;
        while i < n {
            if A.data[i * d + c] == B.data[i * d + c] {
                ok += 1;
            }
            i += 1;
        }
        acc += u.safe_div(float(ok), float(n));
        c += 1;
    }
    return acc / float(d);
}

// ---------------------------------------------------------------------------
// phase-1 additions: calibration, multilabel-friendly losses, pairwise surface
// ---------------------------------------------------------------------------

/// Reliability data for a probability classifier: bin the predicted
/// probabilities, then report the mean predicted probability and the observed
/// positive fraction per bin. `strategy` is `"uniform"` (equal-width bins) or
/// `"quantile"` (equal-count bins). Returns a map with keys `prob_true`,
/// `prob_pred` (both float lists, one entry per non-empty bin) and `bin_edges`
/// (float list of length n_bins + 1 — the bin boundaries actually used).
///
/// Works with `plot_calibration`-style figures by plotting `prob_pred` against
/// `prob_true`; the diagonal is perfect calibration.
public fn calibration_curve(y_true, y_prob, n_bins: int = 5, strategy: string = "uniform") -> map {
    let p = label_pair("calibration_curve", y_true, y_prob);
    let a = p["a"];
    let s = p["b"];
    if n_bins < 2 {
        throw "calibration_curve: n_bins must be >= 2";
    }
    if strategy != "uniform" and strategy != "quantile" {
        throw "calibration_curve: strategy must be 'uniform' or 'quantile'";
    }
    // positive indicator and probability in [0, 1]
    let pos = list();
    let pr = list();
    let i = 0;
    while i < len(a) {
        if s[i] < 0.0 or s[i] > 1.0 {
            throw "calibration_curve: probabilities must lie in [0, 1]";
        }
        let t = 0.0;
        if a[i] == 1.0 {
            t = 1.0;
        }
        pos.push(t);
        pr.push(s[i]);
        i += 1;
    }
    // bin edges
    let edges = list();
    if strategy == "uniform" {
        let j = 0;
        while j <= n_bins {
            edges.push(float(j) / float(n_bins));
            j += 1;
        }
    } else {
        let sorted = u.sort_floats(pr);
        let j = 0;
        while j <= n_bins {
            // quantile edges: q = j / n_bins; use the sorted sample value
            let q = float(j) / float(n_bins);
            let idx = int(q * float(len(sorted) - 1) + 0.5);
            edges.push(sorted[idx]);
            j += 1;
        }
        // edges must be strictly increasing for the binning below
        let j2 = 1;
        while j2 < len(edges) {
            if edges[j2] <= edges[j2 - 1] {
                edges[j2] = edges[j2 - 1] + 1.0e-12;
            }
            j2 += 1;
        }
    }
    let sum_pos = list();
    let sum_pr = list();
    let cnt = list();
    let sj = 0;
    while sj < n_bins {
        sum_pos.push(0.0);
        sum_pr.push(0.0);
        cnt.push(0);
        sj += 1;
    }
    i = 0;
    while i < len(pr) {
        // locate the bin: last edge <= p, with the top bin inclusive
        let b = n_bins - 1;
        let bj = 0;
        while bj < n_bins {
            if pr[i] < edges[bj + 1] or (bj == n_bins - 1 and pr[i] <= edges[n_bins]) {
                b = bj;
                // first matching bin wins for uniform; keep scanning for the
                // first bin whose upper edge contains p
                bj = n_bins;
            } else {
                bj += 1;
            }
        }
        sum_pos[b] += pos[i];
        sum_pr[b] += pr[i];
        cnt[b] += 1;
        i += 1;
    }
    let prob_true = list();
    let prob_pred = list();
    let cj = 0;
    while cj < n_bins {
        if cnt[cj] > 0 {
            prob_true.push(sum_pos[cj] / float(cnt[cj]));
            prob_pred.push(sum_pr[cj] / float(cnt[cj]));
        }
        cj += 1;
    }
    if len(prob_true) == 0 {
        throw "calibration_curve: no non-empty bins (check probability range)";
    }
    return map("prob_true", prob_true, "prob_pred", prob_pred, "bin_edges", edges);
}

/// Fraction of labels that differ. For single-label classification this is
/// `1 - accuracy_score`; for a 2-D indicator matrix it is the fraction of
/// differing cells over all samples x labels (sklearn's multilabel form).
public fn hamming_loss(y_true, y_pred) -> float {
    let t2 = is_indicator(y_true);
    let p2 = is_indicator(y_pred);
    if t2 != p2 {
        throw "hamming_loss: y_true and y_pred must both be 1-D label vectors or both be 2-D indicator matrices";
    }
    if t2 {
        let A = indicator_matrix("hamming_loss: y_true", y_true);
        let B = indicator_matrix("hamming_loss: y_pred", y_pred);
        if A.shape[0] != B.shape[0] or A.shape[1] != B.shape[1] {
            throw "hamming_loss: shape mismatch — y_true is " + ll.shape_str(A.shape) +
                  ", y_pred is " + ll.shape_str(B.shape);
        }
        let wrong = 0;
        let i = 0;
        while i < A.shape[0] * A.shape[1] {
            if A.data[i] != B.data[i] {
                wrong += 1;
            }
            i += 1;
        }
        return u.safe_div(float(wrong), float(A.shape[0] * A.shape[1]));
    }
    let p = label_pair("hamming_loss", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let wrong = 0;
    let i = 0;
    while i < len(a) {
        if a[i] != b[i] {
            wrong += 1;
        }
        i += 1;
    }
    return float(wrong) / float(len(a));
}

/// Jaccard similarity of the label sets. With the default
/// `average = "binary"` and `pos_label`, a single TP/(TP+FP+FN) score.
/// `"macro"` / `"weighted"` average the per-class Jaccard (zero-division
/// classes contribute 0, matching sklearn); `"micro"` pools the counts.
public fn jaccard_score(y_true, y_pred, average: string = "binary", pos_label: float = 1.0, labels = null) -> float {
    let p = label_pair("jaccard_score", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    if average == "binary" {
        let tp = 0;
        let fp = 0;
        let fnm = 0;
        let i = 0;
        while i < len(a) {
            if a[i] == pos_label and b[i] == pos_label {
                tp += 1;
            } else {
                if a[i] != pos_label and b[i] == pos_label {
                    fp += 1;
                }
                if a[i] == pos_label and b[i] != pos_label {
                    fnm += 1;
                }
            }
            i += 1;
        }
        let denom = float(tp + fp + fnm);
        if denom == 0.0 {
            return 0.0;
        }
        return float(tp) / denom;
    }
    if average == "micro" {
        let tp = 0;
        let fp = 0;
        let fnm = 0;
        let classes = unique_labels(a);
        let ci = 0;
        while ci < len(classes) {
            let c = classes[ci];
            let i = 0;
            while i < len(a) {
                if a[i] == c and b[i] == c {
                    tp += 1;
                } else {
                    if a[i] != c and b[i] == c {
                        fp += 1;
                    }
                    if a[i] == c and b[i] != c {
                        fnm += 1;
                    }
                }
                i += 1;
            }
            ci += 1;
        }
        let denom = float(tp + fp + fnm);
        if denom == 0.0 {
            return 0.0;
        }
        return float(tp) / denom;
    }
    if average == "macro" or average == "weighted" {
        let classes = unique_labels(a);
        if labels != null {
            classes = labels;
        }
        let per = list();
        let wsum = 0.0;
        let ci = 0;
        while ci < len(classes) {
            let c = classes[ci];
            let tp = 0;
            let fp = 0;
            let fnm = 0;
            let i = 0;
            while i < len(a) {
                if a[i] == c and b[i] == c {
                    tp += 1;
                } else {
                    if a[i] != c and b[i] == c {
                        fp += 1;
                    }
                    if a[i] == c and b[i] != c {
                        fnm += 1;
                    }
                }
                i += 1;
            }
            let denom = float(tp + fp + fnm);
            let j = 0.0;
            if denom > 0.0 {
                j = float(tp) / denom;
            }
            per.push(j);
            let sup = 0;
            i = 0;
            while i < len(a) {
                if a[i] == c {
                    sup += 1;
                }
                i += 1;
            }
            wsum += float(sup);
            ci += 1;
        }
        let acc = 0.0;
        let ck = 0;
        while ck < len(classes) {
            if average == "macro" {
                acc += per[ck];
            } else {
                // weighted: weight = support / total support
                let c2 = classes[ck];
                let sup2 = 0;
                let i2 = 0;
                while i2 < len(a) {
                    if a[i2] == c2 {
                        sup2 += 1;
                    }
                    i2 += 1;
                }
                acc += per[ck] * u.safe_div(float(sup2), wsum);
            }
            ck += 1;
        }
        return u.safe_div(acc, float(len(classes)));
    }
    throw "jaccard_score: average must be 'binary', 'micro', 'macro' or 'weighted'";
}

/// Binary hinge loss. `y_true` holds the two class labels; `pred_decision`
/// holds margin-style scores (positive = second label). With `labels = null`
/// the two labels are taken from the sorted unique values of `y_true` and
/// mapped to {-1, +1}; pass `labels = list(lo, hi)` to control the mapping.
/// Multiclass hinge is not provided — see limitations.md.
public fn hinge_loss(y_true, pred_decision, labels = null) -> float {
    let p = label_pair("hinge_loss", y_true, pred_decision);
    let a = p["a"];
    let s = p["b"];
    let cls = labels;
    if cls == null {
        cls = unique_labels(a);
    }
    if len(cls) != 2 {
        throw "hinge_loss: exactly two labels are required, got " + string(len(cls));
    }
    let lo = cls[0];
    let hi = cls[1];
    let acc = 0.0;
    let i = 0;
    while i < len(a) {
        // sign: +1 when the true label is the positive (hi) class
        let y = -1.0;
        if a[i] == hi {
            y = 1.0;
        } else {
            if a[i] != lo {
                throw "hinge_loss: label " + string(a[i]) + " is outside the label set";
            }
        }
        let m = 1.0 - y * s[i];
        if m > 0.0 {
            acc += m;
        }
        i += 1;
    }
    return acc / float(len(a));
}

/// Mean Gamma deviance: `2 * mean( ln(mu / y) + y / mu - 1 )` with `mu = y_pred`.
/// Strictly positive on both sides — zeros throw, matching the honest
/// positivity requirement of the Gamma family.
public fn mean_gamma_deviance(y_true, y_pred) -> float {
    let p = label_pair("mean_gamma_deviance", y_true, y_pred);
    let a = p["a"];
    let b = p["b"];
    let s = 0.0;
    let i = 0;
    while i < len(a) {
        let mu = b[i];
        let y = a[i];
        if mu <= 0.0 {
            throw "mean_gamma_deviance: y_pred must be strictly positive";
        }
        if y <= 0.0 {
            throw "mean_gamma_deviance: y_true must be strictly positive";
        }
        s += 2.0 * (ln(mu / y) + y / mu - 1.0);
        i += 1;
    }
    return s / float(len(a));
}

/// Cosine similarity matrix. `X1` / `X2` are 1-D vectors or 2-D NDArrays
/// (rows are samples); a 1-D input is treated as a single row. Returns an
/// (n1, n2) NDArray; zero rows map to similarity 0 (sklearn's convention).
public fn cosine_similarity(X1, X2 = null) {
    let A = core.to_2d(X1, "cosine_similarity");
    let B = A;
    if X2 != null {
        B = core.to_2d(X2, "cosine_similarity");
    }
    let n1 = A.shape[0];
    let n2 = B.shape[0];
    let d = A.shape[1];
    if B.shape[1] != d {
        throw "cosine_similarity: X1 has " + string(d) + " features, X2 has " + string(B.shape[1]);
    }
    let norms1 = list();
    let i = 0;
    while i < n1 {
        let s = 0.0;
        let c = 0;
        while c < d {
            let v = A.data[i * d + c];
            s += v * v;
            c += 1;
        }
        norms1.push(sqrt(s));
        i += 1;
    }
    let norms2 = list();
    i = 0;
    while i < n2 {
        let s = 0.0;
        let c = 0;
        while c < d {
            let v = B.data[i * d + c];
            s += v * v;
            c += 1;
        }
        norms2.push(sqrt(s));
        i += 1;
    }
    let rows = list();
    i = 0;
    while i < n1 {
        let row = list();
        let j = 0;
        while j < n2 {
            if norms1[i] == 0.0 or norms2[j] == 0.0 {
                row.push(0.0);
            } else {
                let s = 0.0;
                let c = 0;
                while c < d {
                    s += A.data[i * d + c] * B.data[j * d + c];
                    c += 1;
                }
                row.push(s / (norms1[i] * norms2[j]));
            }
            j += 1;
        }
        rows.push(row);
        i += 1;
    }
    return u.from_rows(rows, n2);
}

/// Element-wise distances between corresponding rows of `X1` and `X2`
/// (paired, not the cross matrix). `metric` is `"euclidean"`, `"manhattan"`,
/// `"cosine"` or `"chebyshev"`.
public fn paired_distances(X1, X2, metric: string = "euclidean") -> list {
    let A = core.to_2d(X1, "paired_distances");
    let B = core.to_2d(X2, "paired_distances");
    let n = A.shape[0];
    if B.shape[0] != n {
        throw "paired_distances: X1 has " + string(n) + " rows, X2 has " + string(B.shape[0]);
    }
    let d = A.shape[1];
    if B.shape[1] != d {
        throw "paired_distances: X1 has " + string(d) + " features, X2 has " + string(B.shape[1]);
    }
    if metric != "euclidean" and metric != "manhattan" and metric != "cosine" and metric != "chebyshev" {
        throw "paired_distances: metric must be 'euclidean', 'manhattan', 'cosine' or 'chebyshev'";
    }
    let out = list();
    let i = 0;
    while i < n {
        let s = 0.0;
        let dot = 0.0;
        let na = 0.0;
        let nb = 0.0;
        let c = 0;
        while c < d {
            let va = A.data[i * d + c];
            let vb = B.data[i * d + c];
            if metric == "euclidean" {
                let dd = va - vb;
                s += dd * dd;
            } else {
                if metric == "manhattan" {
                    s += abs(va - vb);
                } else {
                    if metric == "chebyshev" {
                        let dd = abs(va - vb);
                        if dd > s {
                            s = dd;
                        }
                    } else {
                        dot += va * vb;
                        na += va * va;
                        nb += vb * vb;
                    }
                }
            }
            c += 1;
        }
        if metric == "euclidean" {
            out.push(sqrt(s));
        } else {
            if metric == "cosine" {
                if na == 0.0 or nb == 0.0 {
                    out.push(1.0);
                } else {
                    out.push(1.0 - dot / (sqrt(na) * sqrt(nb)));
                }
            } else {
                out.push(s);
            }
        }
        i += 1;
    }
    return out;
}
