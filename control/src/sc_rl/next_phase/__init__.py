"""Next-phase ("NP") study of score centering (configs/next_phase/DESIGN.md): when does SC change training outcomes?

plan    seed specs, Stage 0 pilots, gate-resolved cell table, Stage 1 confirmatory run list (paired, ordered)
gates   G1 learnability, G2 weak-critic manipulation check, G3 Gaussian K rule; SC-off pilot runs only
drift   offline episode-level split of the SC correction into systematic drift and zero-mean noise (G2, Stage 2)
stats   Monte Carlo sign-flip, paired CIs, Holm, paired-by-seed and interaction contrasts
freeze  preregistration + run manifest with sha256 (+ analysis-code hashes), and the checks done before every launch
runner  child entry point of Stage 1 runs: refuses if the training code differs from the frozen hash, then the
        follow-up runner (frozen-manifest config check, run lock, trainer)
analyze the pre-registered Stage 1 analysis (DESIGN.md section 5) from the frozen files, with the run audit

This package drives the study only: it is not part of the training-code hash (sc_rl.followup.config.FOLLOWUP_CODE);
the files that compute the Stage 1 numbers are hashed separately at freeze (freeze.ANALYSIS_CODE).  Every training
run goes through the follow-up executor, runner and trainer.
"""
