# Pilot report

Research and teaching use only. Not a medical device.

## Environment
```
python 3.13.18
torch 2.14.1+cu130
transformers 5.27.1
peft 0.22.0
numpy 2.4.6
pandas 2.2.3
gpu Tesla T4
cuda 13.0
```
## 1. Model
- `Qwen/Qwen3-0.6B`, float32, on cuda:0
- architecture: {"hidden_size": 1024, "layers": 28, "query_heads": 16, "kv_heads": 8, "head_dim": 128, "q_proj": [1024, 2048], "k_proj": [1024, 1024], "v_proj": [1024, 1024], "o_proj": [2048, 1024], "vocab_size": 151936}
- letter token ids ' A'..' J': [362, 425, 356, 422, 468, 434, 479, 472, 358, 619] (single and distinct in both prompt formats)
- LoRA r=8 on ['q_proj', 'v_proj']: 1,146,880 trainable = hand formula 1,146,880 (0.192% of 596,049,920)
- full fine-tuning would need about 8.9 GB for weights, gradients and Adam states (16 bytes per parameter)

## 2. Data
- held-out conditions: Acute pulmonary edema, Acute rhinosinusitis, GERD, Panic attack, Pericarditis, Pulmonary embolism, Pulmonary neoplasm, Scombroid food poisoning
- train_fast: 4,920 patients
- train_full: 24,260 patients
- val: 1,988 patients
- test_seen: 2,436 patients
- test_unseen: 800 patients
- test_none: 984 patients

Five converted patients (raw evidence codes, then the text the model reads):

`['E_46', 'E_66', 'E_87', 'E_116', 'E_119', 'E_124', 'E_201', 'E_204_@_V_10', 'E_207', 'E_214', 'E_222', 'E_226']...`
```
Patient: male, 21.
Presenting complaint: Are you experiencing shortness of breath or difficulty breathing in a significant way? Yes.
Findings:
- Have you had 2 or more asthma attacks in the past year? Yes.
- Have you had a cold in the last 2 weeks? Yes.
- Do you have a cough? Yes.
- Are you exposed to secondhand cigarette smoke on a daily basis? Yes.
- Have you been diagnosed with chronic sinusitis? Yes.
- Do you have any family members who have asthma? Yes.
```
True condition: Bronchospasm / acute asthma exacerbation

`['E_25', 'E_53', 'E_54_@_V_112', 'E_54_@_V_179', 'E_54_@_V_180', 'E_54_@_V_192', 'E_55_@_V_89', 'E_55_@_V_109', 'E_55_@_V_125', 'E_55_@_V_126', 'E_55_@_V_166', ...`
```
Patient: female, 56.
Presenting complaint: Do you have nasal congestion or a clear runny nose? Yes.
Findings:
- Characterize your pain: haunting, a knife stroke, tugging, sharp.
- Do you feel that your eyes produce excessive tears? Yes.
- Do you feel pain somewhere? forehead, cheek(L), eye(R), eye(L), temple(R).
- Have any of your family members been diagnosed with cluster headaches? Yes.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
- Do you take medication that dilates your blood vessels? Yes.
```
True condition: Cluster headache

`['E_53', 'E_54_@_V_181', 'E_54_@_V_192', 'E_55_@_V_108', 'E_55_@_V_125', 'E_55_@_V_126', 'E_55_@_V_166', 'E_55_@_V_167', 'E_56_@_4', 'E_57_@_V_25', 'E_57_@_V_12...`
```
Patient: male, 59.
Presenting complaint: Have you lost your sense of smell? Yes.
Findings:
- How intense is the pain? 4/10.
- Do you have a deviated nasal septum? Yes.
- Do you have polyps in your nose? Yes.
- How fast did the pain appear? 3/10.
- Do you smoke cigarettes? Yes.
- Have you ever had pneumonia? Yes.
```
True condition: Chronic rhinosinusitis

`['E_53', 'E_54_@_V_161', 'E_54_@_V_181', 'E_55_@_V_56', 'E_55_@_V_159', 'E_55_@_V_160', 'E_56_@_3', 'E_57_@_V_123', 'E_58_@_3', 'E_59_@_5', 'E_66', 'E_91', 'E_1...`
```
Patient: male, 25.
Presenting complaint: Do you have pain somewhere, related to your reason for consulting? Yes.
Findings:
- Do you have a fever (either felt or measured with a thermometer)? Yes.
- Are your vaccinations up to date? Yes.
- Does the pain radiate to another location? nowhere.
- Do you feel pain somewhere? side of the chest(L), breast(R), breast(L).
- Are you experiencing shortness of breath or difficulty breathing in a significant way? Yes.
- Have you traveled out of the country in the last 4 weeks? No.
```
True condition: Bronchitis

`['E_31', 'E_72', 'E_77', 'E_125', 'E_198', 'E_199', 'E_201', 'E_204_@_V_10', 'E_214']...`
```
Patient: male, 45.
Presenting complaint: Do you have a cough that produces colored or more abundant sputum than usual? Yes.
Findings:
- Have you had one or several flare ups of chronic obstructive pulmonary disease (COPD) in the past year? Yes.
- Do you work in construction? Yes.
- Do you have a cough? Yes.
- Do you have severe Chronic Obstructive Pulmonary Disease (COPD)? Yes.
- Have you ever been diagnosed with gastroesophageal reflux? Yes.
- Have you noticed a wheezing sound when you exhale? Yes.
```
True condition: Acute COPD exacerbation / infection

## 3. Zero-shot (E0) prompt formats
- prompt tokens (chat format, 200 examples): median 218, max 272
- plain: accuracy 0.090, macro-F1 0.130, ECE 0.610, NLL 3.593; letter max deviation 0.080; 125.9 ms per example
- chat: accuracy 0.060, macro-F1 0.082, ECE 0.903, NLL 8.718; letter max deviation 0.025; 117.2 ms per example
- chosen: **plain**, used for all runs from now on
- prompts over 512 tokens (findings dropped): 0 of 4424
- E0 on all of test_seen (2436): accuracy 0.079, macro-F1 0.121, ECE 0.619, NLL 3.615

## 4. LoRA training (E1, 300 steps on train_fast)
- 300 steps (0.98 epochs), 0.93 s per step without validation, 6.8 min total
- peak GPU memory 6.64 GB; adapter on disk 4.4 MB; best val NLL 0.668 at step 300

## 5. Evaluation
- E0: accuracy 0.079, macro-F1 0.121, ECE 0.619, NLL 3.615
- E1: accuracy 0.812, macro-F1 0.824, ECE 0.032, NLL 0.549
- E1 after temperature scaling (T = 0.996, fitted on val): accuracy 0.812, macro-F1 0.824, ECE 0.032, NLL 0.549
- zero-shot temperature on val: T = 4.438
- accuracy is below 97%: keep `max_findings = 6`

## Decisions (recorded 23 Dec 2026)

- **Prompt format: plain.** Chat scored lower zero-shot (6.0% vs 9.0% on 200 examples) and was far less calibrated (NLL 8.7 vs 3.6). Fixed for all runs.
- **`max_findings = 6` kept.** E1 reached 81.2% on `test_seen`, well below the 97% saturation limit, so the ablations have room to differ.
- **Versions:** the pinned transformers 5.27.1 and peft 0.22.0 work on Colab (Python 3.13, torch 2.14.1+cu130). Torch stays the platform's build.

## Findings to carry forward

- **Zero-shot abstains.** E0 answers "none of these" for 79.5% of `test_seen` patients, which is why its accuracy (7.9%) is below chance (10%). The probability it gives the correct option is 9.6% on average. E0b (contextual calibration) and a "real options only" zero-shot score should be reported next to E0.
- **After one epoch, LoRA is not overconfident:** ECE 0.032 and T = 0.996. The spec's E7 hypothesis is not confirmed at this training length. Zero-shot is the overconfident model (T = 4.4).
- **Training was still improving:** the best val NLL was at the last step (300), so `train_full` or more epochs should help.
- **Hardest conditions:** pneumonia (20% correct; often answered "none of these"), URTI (30%), and unstable vs stable angina, which are confused in both directions. Severe-condition accuracy is 82.1% (840 patients).
- **Cost:** 0.93 s per step and 6.6 GB peak memory at micro-batch 8, so one `train_fast` epoch takes about 5 minutes on a T4. Full fine-tuning would need about 8.9 GB for weights, gradients and Adam states alone.
