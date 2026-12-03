//! Checks for float parameters. Each rejects NaN and infinities as well as values
//! outside its range: a comparison with NaN is always false, so a check written as
//! `x <= 0.0` lets NaN through.

use crate::{AudioSampleError, AudioSampleResult, ParameterError};

/// `value` is finite. Otherwise [`ParameterError::InvalidValue`] naming `parameter`.
#[inline]
pub(crate) fn finite(parameter: &str, value: f64) -> AudioSampleResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            parameter,
            format!("got {value}; pass a finite number"),
        )))
    }
}

/// `value` is finite and above 0. Otherwise [`ParameterError::OutOfRange`] naming
/// `parameter`.
#[inline]
pub(crate) fn finite_positive(parameter: &str, value: f64) -> AudioSampleResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(AudioSampleError::Parameter(ParameterError::out_of_range(
            parameter,
            value,
            "> 0",
            "finite",
            format!("pass a finite `{parameter}` above 0"),
        )))
    }
}

/// `value` is finite and not below 0. Otherwise [`ParameterError::OutOfRange`] naming
/// `parameter`.
#[inline]
pub(crate) fn finite_non_negative(parameter: &str, value: f64) -> AudioSampleResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(AudioSampleError::Parameter(ParameterError::out_of_range(
            parameter,
            value,
            "0",
            "finite",
            format!("pass a finite `{parameter}` of 0 or more"),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_reject_nan_and_infinities() {
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(finite("x", v).is_err());
            assert!(finite_positive("x", v).is_err());
            assert!(finite_non_negative("x", v).is_err());
        }
        assert!(finite_positive("x", 0.0).is_err());
        assert!(finite_non_negative("x", -1e-300).is_err());
        assert_eq!(finite_non_negative("x", 0.0).unwrap(), 0.0);
        assert_eq!(finite_positive("x", 2.0).unwrap(), 2.0);
        assert_eq!(finite("x", -2.0).unwrap(), -2.0);
    }
}
