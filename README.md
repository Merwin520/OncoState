# OncoState

Research code for *Keeping longitudinal clinical AI assessments of cancer valid as evidence evolves*.

## Framework overview

![OncoState framework for longitudinal cancer assessment](assets/oncostate_overview.png)

*Figure 1. OncoState links each patient assessment to its supporting evidence, checks whether alternative lesion matches change the assessment, and updates affected assessments when new evidence arrives.*

## Code guide

| Task | Where to start |
| --- | --- |
| Maintain patient states and process clinician corrections | [Clinician coevolution workflow](exp26_clinician_coevolution/) |
| Calibrate and evaluate lesion correspondence in longitudinal CT | [CDT-R driver](experiments/cdtr/run_cdtr.py) and [configuration](experiments/cdtr/configs/cdtr.yaml) |
| Evaluate acceptance and reassess decisions after evidence changes | [Acceptance](experiments/decision_validity/run_acceptance.py) and [revision](experiments/decision_validity/run_revision.py) |
| Evaluate the hybrid lesion matcher | [Hybrid matching script](experiments/exp1_hybrid_cdtr/run_hybrid_cdtr.py) |
| Run longitudinal glioma agent experiments | [Assessment](experiments/oncostate_llm_agent/glioma_onco_agent.py) and [revision](experiments/oncostate_llm_agent/glioma_revision_agent.py) |
| Analyze clinician readings against dataset annotations | [Reader analysis](experiments/reader_study/original_reference_readers.py) |

## Running the CT example

Use the [CT runtime requirements](environment/requirements_ct_runtime.txt) to set up the Python environment. Prepare the longitudinal CT input bundle expected by the [data adapter](experiments/cdtr/cdtr/data.py) and set the source path in the [cohort configuration](exp26_clinician_coevolution/evaluation/clinician_coevolution.py). From the repository root, run the following commands to export the inputs, calibrate the model, and evaluate the policy on the validation split.

```bash
cd experiments/cdtr
python -m cdtr.data
python run_cdtr.py calibrate
python run_cdtr.py run --split policy_validation
```

The calibration threshold is written to `results/calibration.json` and the validation output to `results/policy_validation/cdtr.json`, both under `experiments/cdtr/`.
