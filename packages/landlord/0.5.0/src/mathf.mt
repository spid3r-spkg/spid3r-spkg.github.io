// mathf.mt — thin scalar math wrappers.
//
// ops.mt (and the other high-level modules) expose array-level functions with
// the same names as the Spid3r builtins (sqrt, exp, sin, ...). Inside those
// modules the array-level name shadows the builtin, so every scalar call is
// routed through this module instead — here the builtins are untouched and
// resolve to the runtime.

public fn m_abs(v: float) -> float {
    return abs(v);
}

public fn m_floor(v: float) -> float {
    return floor(v);
}

public fn m_ceil(v: float) -> float {
    return ceil(v);
}

public fn m_round(v: float) -> float {
    return round(v);
}

public fn m_sqrt(v: float) -> float {
    return sqrt(v);
}

public fn m_pow(base: float, exponent: float) -> float {
    return pow(base, exponent);
}

public fn m_exp(v: float) -> float {
    return exp(v);
}

public fn m_ln(v: float) -> float {
    return ln(v);
}

public fn m_log2(v: float) -> float {
    return log2(v);
}

public fn m_log10(v: float) -> float {
    return log10(v);
}

public fn m_sin(v: float) -> float {
    return sin(v);
}

public fn m_cos(v: float) -> float {
    return cos(v);
}

public fn m_tan(v: float) -> float {
    return tan(v);
}

public fn m_asin(v: float) -> float {
    return asin(v);
}

public fn m_acos(v: float) -> float {
    return acos(v);
}

public fn m_atan(v: float) -> float {
    return atan(v);
}

public fn m_atan2(y: float, x: float) -> float {
    return atan2(y, x);
}

/// min of two scalars (the builtin needs 2+ arguments).
public fn m_min2(a: float, b: float) -> float {
    if a <= b {
        return a;
    }
    return b;
}

/// max of two scalars.
public fn m_max2(a: float, b: float) -> float {
    if a >= b {
        return a;
    }
    return b;
}

public fn m_exp2(v: float) -> float {
    return pow(2.0, v);
}
