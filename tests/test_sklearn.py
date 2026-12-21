# scikit-learn's own estimator checks. The expected failures are properties of the method, not
# gaps in the wrapper: several checks force n_components=1, which the method does not offer.

import warnings

from sklearn.utils.estimator_checks import parametrize_with_checks

from flodr import FloDR

XFAIL = dict.fromkeys(
    [
        "check_fit2d_1sample",
        "check_fit2d_1feature",
        "check_fit2d_predict1d",
        "check_methods_subset_invariance",
        "check_methods_sample_order_invariance",
        "check_dont_overwrite_parameters",
    ],
    "the check forces n_components=1",
)


@parametrize_with_checks(
    [FloDR(max_iter=20, device="cpu", verbose=False, advanced=dict(hid=64))],
    expected_failed_checks=lambda est: XFAIL,
)
def test_sklearn_checks(estimator, check):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check(estimator)
