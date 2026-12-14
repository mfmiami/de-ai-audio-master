"""Use the engine shipped with the current distribution."""

if __name__ == "deai_master.comparisons":
    from .. import _engine as dsp
else:
    # The standalone scripts run without an installed deai_master package.
    import clean_analog_master as dsp
