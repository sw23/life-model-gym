# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""From a plain-language description to a household spec, and to advice: ``python -m life_model_gym.intake FILE``.

* :mod:`life_model_gym.intake.session`: the whole session, from the description to the adviser's report.
* :mod:`life_model_gym.intake.form`: :class:`~life_model_gym.intake.form.IntakeForm` (every fact a person states about
  their household, every field optional) and :func:`~life_model_gym.intake.form.form_to_spec` (the spec, the required
  fields that are missing and the assumptions made for what was not stated).
* :mod:`life_model_gym.intake.extractors` and :mod:`life_model_gym.intake.model_extractor`: what reads the description,
  by patterns or with a local language model (:mod:`life_model_gym.intake.adapter` loads the fine-tuned one).
* :mod:`life_model_gym.intake.review`: what a person is asked to confirm.

How they are scored and trained is :mod:`life_model_gym.intake_lab`.
"""
