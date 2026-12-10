# Literature Review: Accident Anticipation for Motorcyclists from Helmet-Camera Video

Dec 10, 2026 · @Mahdi

## Introduction and scope

No published study found in this review predicts collision risk for motorcyclists from helmet-camera video with time-to-event risk levels. The nearest work is dashcam accident anticipation on car-centred benchmarks, plus two recent two-wheeler datasets from India that do not address collisions.

This review supports a thesis on rider-centric accident risk prediction in Bangladeshi traffic. The thesis model takes 2.4 s windows of helmet-camera video and outputs four risk levels (safe, slight, moderate, high) plus an estimated time to collision. Labels come from marked collision, near-miss and loss-of-control times, binned by time to event: high under 1.5 s, moderate 1.5–3 s, slight 3–4.5 s, safe 6 s or more.

The review covers four areas:

- dashcam accident-anticipation datasets and their metrics
- the main anticipation methods and their reported results
- two-wheeler and rider-perspective video work
- vision and risk studies from Bangladesh

## Search method

The search ran on 10 December 2026 using general web search, followed by reading the full text of the most relevant papers where available.

- **Search terms:** motorcycle accident anticipation; helmet camera first-person video; ego-centric rider crash prediction and time-to-accident; two-wheeler near-miss egocentric dataset; dashcam accident anticipation benchmarks (DAD, CCD, DoTA, AP, mTTA); Bangladesh motorcycle accident risk prediction.
- **Included:** video-based accident or collision anticipation; two-wheeler or rider-perspective video datasets; Bangladesh road-safety work using vision or risk modelling.
- **Excluded:** accident detection after the fact from fixed CCTV, unless it informs the method; non-video crash statistics, beyond context.
- **Full text read:** the 2024 benchmark paper with the comparison tables, MOTOR, Ghorbani et al. (2026), and the 2025 review of vision-based accident anticipation. MotoVerse was read from its abstract only.

## Accident-anticipation datasets and metrics

Accident anticipation is benchmarked almost entirely on car dashcam video, with one label per short clip: accident or no accident. DAD is the closest to this thesis, because most of its accidents involve a motorcycle.

| Dataset | Camera and region | Size | Labels | Motorcycle content |
| --- | --- | --- | --- | --- |
| [DAD](https://yuxng.github.io/Papers/2016/chan_accv16.pdf) (Chan et al., 2016) | Dashcam, six cities in Taiwan | 1,750 clips of 5 s at 20 fps: 620 accident, 1,130 normal; split 455/829 train, 165/301 test | Collision fixed at frame 90 of each accident clip | 42.6% motorcycle–car and 15.6% motorcycle–motorcycle collisions |
| CCD (Bao et al., 2020) | Dashcam, YouTube plus BDD100K | 4,500 videos: 1,500 accident, 3,000 normal | Accident time, environment attributes, cause | Vehicle collisions only |
| A3D (Yao et al., 2019) | Dashcam, East Asia | 1,500 clips | Accident start at frame 80 | Includes some cyclist head-camera clips |
| DADA-2000 (Fang et al.) | Dashcam | 2,000 sequences, 658,476 frames | Accident window plus driver attention maps | Not reported |
| [Nexar](https://arxiv.org/pdf/2503.03848) (2025) | Dashcam | About 1,500 benchmark videos | Collision, near-collision, normal | Not reported |

### Metrics

- **Average precision (AP):** area under the precision–recall curve of the per-frame accident score, accident clips against normal ones.
- **Time to accident (TTA):** for an accident at frame τ, TTA = τ − t, where t is the first frame whose score reaches the threshold.
- **Mean TTA (mTTA):** TTA averaged over all thresholds from 0 to 1, not taken at one threshold.
- **TTA@R80:** the TTA at the threshold that gives 80% recall.
- **Nexar** instead reports AP for predictions made 500 ms, 1,000 ms and 1,500 ms before the event.

## Methods and reported results

The best result on DAD in the comparison read for this review is 69.2% AP with 4.26 s mTTA (Liao et al., 2024). The same methods score 98.7–99.7% AP on CCD and 92.3–96.4% on A3D.

&#91;embedded content: Table 1 of Liao et al. (2024), arXiv 2407.16277 · 7 methods, 3 datasets\]

### How the methods work

- **DSA (2016)** applies dynamic spatial attention over detected objects in each frame and feeds the result to an RNN that outputs a per-frame accident score.
- **AdaLEA (2018)** keeps a similar backbone but changes the loss to reward earlier correct predictions.
- **UString (2020)** and **GSC (2023)** model the detected objects as a graph, combining graph convolution with a recurrent network; UString adds Bayesian uncertainty.
- **DSTA (2022)** adds attention across both space and time.
- **Liao et al. (2024)** pair a MobileNetV2 backbone with object localisation and report the best AP and mTTA in this comparison.

Object-level graphs over detections plus a temporal model are the dominant design since 2020. This matches the thesis architecture, which uses a graph attention network over tracked objects and a temporal transformer.

### Inconsistencies between papers

Reported numbers depend on the protocol and are not stable across papers. Liao et al.'s own second table, which compares models by best AP on DAD, gives DSA 63.5% AP / 1.67 s and GSC 68.9% / 1.33 s, against 48.1% / 1.34 s and 60.4% / 2.55 s in their first table. Other recent papers report DAD AP ranging from about 62% to about 90%; those figures were seen only in search summaries and were not verified for this review.

Two patterns hold across sources. AP and mTTA trade off, so a method can gain warning time by raising more false alarms. And DAD, with its motorcycle-heavy Taiwanese traffic, is consistently the hardest benchmark.

## Two-wheeler and rider-perspective work

Three recent works use video from a two-wheeler rider's viewpoint. None of them predicts collisions, and the one dataset with near-collision labels leaves them out of its benchmark because there are too few.

### MOTOR (IIIT Hyderabad, 2026)

[MOTOR](https://arxiv.org/html/2605.22550v1) is the closest dataset to this thesis in camera setup and traffic.

- **Data:** 1,629 sequences, over 25 hours, from 16 riders in dense, unstructured Indian traffic.
- **Sensors:** three GoPro Hero 10 cameras at 1080p and 30 fps (front, helmet, rear), plus eye tracking, audio, GPS at 10 Hz and IMU at 200 Hz.
- **Labels:** riding-behaviour classes, including "near collision", plus a legality label under India's Motor Vehicle Act. Two trained annotators labelled the data, with expert review.
- **Benchmark:** 11-class behaviour classification, with near collision excluded "due to data sparsity", and legality classification.
- **Best results** (Video Swin-T with all modalities): 52.9% accuracy / 51.5 F1 on behaviour, and 69.0% / 53.6 F1 on legality. With RGB video alone the figures are 47.7 / 46.3 and 58.4 / 47.9.
- **Gaps for this thesis:** no event timestamps, no time-to-collision labels and no anticipation task. The text read does not describe whether splits are by rider or by video.

### MotoVerse (IIIT Hyderabad, 2026)

[MotoVerse](https://arxiv.org/abs/2611.06007) is a benchmark of 949 ego-centric manoeuvre clips from motorized two-wheelers in dense, unstructured traffic, with trajectory labels for over 31,000 surrounding road users.

- **Tasks:** anticipating the rider's own manoeuvre, and predicting the trajectories of other road users. Neither is a collision or risk task.
- **Findings in the abstract:** video models reach most of their full-observation accuracy after seeing the first fifth of a manoeuvre, while zero-shot vision-language models need most of it. Errors are highest in left turns and rise under strong ego-motion.
- **Not available to this review:** the full text, so camera mount, classes, horizon and numbers are unknown.

### Ghorbani et al. (Queensland University of Technology, 2026)

[Ghorbani et al.](https://doi.org/10.3390/vehicles8020039) generate short safety advice for riders from point-of-view motorcycle video.

- **Data:** about ten YouTube videos of roughly 50 s each, sampled at 1 frame per second into 250 frames. Camera mount and country are not stated.
- **Method:** YOLOv8n detections, Pixtral 12B scene captions and Mistral-small advice generation, with a rule-based override for large, confident boxes. No model is trained.
- **Result:** of 250 frames, 20 true positives, 4 false negatives, 0 false positives and 226 true negatives for "advice addressed a real risk". That is 98.4% accuracy and 83.3% recall, computed here from the published counts.
- **Gaps for this thesis:** no train/test split, no time-to-collision and no formal inter-annotator agreement.

## Work from Bangladesh

The two Bangladeshi studies found in this review detect helmets in video or model risk from surveys. None predicts collisions from video.

- **[Jamee et al. (IDAA 2025)](https://www.atlantis-press.com/proceedings/idaa-25/126024914)**, "Real-Time Motorbike Helmet Detection System Using Hybrid Deep Learning Model", combine YOLOv8 detection, ResNet50 rider classification and Paddle OCR for licence plates. Training data is the Kaggle Helmet Detection Dataset plus Bangladeshi road footage. The abstract reports precision 0.929, recall 0.932 and mAP@0.5 of 0.949, without saying whether these cover the detector alone.
- **[Tahmid et al. (engrXiv preprint, 2025)](https://engrxiv.org/preprint/view/5878)** survey 1,559 road users, who rate motorcycle risk factors on a 1–5 scale. A Random Forest reaches 74.36% accuracy predicting the "traffic control and law" rating, and a 1D CNN 69%. The target is perceived risk, not crashes.

The helmet study trains its detector partly on local footage, the same step this thesis takes with the ODS\_New dataset for Bangladeshi road users such as rickshaws and CNGs.

## Research gap and positioning of this thesis

No work found combines a helmet camera, a motorcycle rider, collision anticipation and graded time-to-event labels. Each existing line of work covers at most two of these.

| Work | Camera | Rider and traffic | Task | Event timing labels | Split reported |
| --- | --- | --- | --- | --- | --- |
| DSA to Liao et al. (DAD) | Car dashcam | Car viewpoint; Taiwan, motorcycle-heavy | Accident vs normal per clip, per-frame score | Collision frame fixed at frame 90 | Fixed train/test clip split |
| MOTOR | Helmet, front and rear | Motorcycle rider; India | Behaviour and legality classification | None; near collision excluded | Not stated |
| MotoVerse | Ego-centric, mount unknown | Two-wheeler rider; dense unstructured traffic | Manoeuvre anticipation, trajectory prediction | Not collision-related | Not known |
| Ghorbani et al. | POV, mount unknown | Motorcycle rider; country unknown | Safety advice per frame | None | No split, no training |
| Jamee et al. | Road footage | Bangladesh | Helmet detection | None | Not stated |
| **This thesis** | **Helmet** | **Motorcycle rider; Bangladesh** | **Four risk levels plus time to collision** | **Marked events, binned 1.5 / 3 / 4.5 / 6 s** | **5 folds split by video** |

Three features of the thesis have no direct precedent in this review:

1. Labels binned by time to the next marked event, with thresholds set for motorcycles rather than cars.
2. A rider-centred interaction graph in which the rider is a node, with looming and bearing features measured from the helmet view.
3. Ego-motion estimated from the video itself in place of vehicle sensors, which a helmet camera lacks.

The claim of novelty should be phrased as "to our knowledge": the search covered public web sources up to December 2026 and may have missed regional or non-English work.

## Implications for evaluating the thesis

The thesis results cannot be placed directly beside the published DAD numbers, because the task and protocol differ. Three steps would make a fair comparison possible.

| Aspect | Dashcam benchmarks | This thesis |
| --- | --- | --- |
| Unit of prediction | Per-frame score within a 5 s clip | Risk level for each 2.4 s window |
| Classes | Accident vs normal | Safe, slight, moderate, high |
| Event position | Fixed (frame 90 in DAD) | Anywhere in a full ride |
| Main metrics | AP, mTTA over all thresholds | Macro-F1, risky recall, ordinal error, AUC; anticipation AP, warning time and false alarms per minute at one threshold |
| Split | Fixed clip split | Folds grouped by video |

1. **Report DAD-style metrics on the thesis data.** Collapse the risk levels to one alarm score and report AP and mTTA averaged over all thresholds, plus TTA at 80% recall.
2. **Evaluate on DAD itself.** Its accident time is known for every clip, so its clips can be labelled with the thesis time-to-event bins. This places one thesis result directly in the comparison chart above, on motorcycle-heavy traffic.
3. **Keep the non-learned baseline.** A looming time-to-contact rule, already in the thesis code, shows how much the learned model adds over a simple physical cue. Published methods are rarely compared with such a rule.

False alarms per minute of safe riding should be reported alongside AP and warning time. AP and mTTA trade off, and a rider-facing warning system is unusable if it alarms constantly.

## Limitations of this review

The review is a targeted search, not a systematic review, and its conclusions should be checked against academic databases before submission.

- **Search scope:** general web search only; Scopus, IEEE Xplore and Google Scholar were not queried directly, and non-English work was not covered.
- **Partial reading:** MotoVerse was read from its abstract only. The Jamee et al. helmet paper and the Tahmid et al. survey were read from their abstracts and extracted PDF text.
- **Single source for the results chart:** all DAD, CCD and A3D numbers come from Liao et al. (2024), Table 1. The original papers were not checked, and that paper's Table 2 disagrees on several values.
- **Unverified figures:** newer DAD AP claims mentioned in the methods section were seen only in search summaries.

## References

1. Chan, F.-H., Chen, Y.-T., Xiang, Y., Sun, M. (2016). [Anticipating Accidents in Dashcam Videos](https://yuxng.github.io/Papers/2016/chan_accv16.pdf). ACCV 2016. Introduces DAD and DSA.
2. Liao, H., et al. (2024). [When, Where, and What? A Novel Benchmark for Accident Anticipation and Localization with Large Language Models](https://arxiv.org/html/2407.16277v2). arXiv 2407.16277. Source of the results chart.
3. Paturkar, V. A., Gangisetty, S., Jawahar, C. V. (2026). [MOTOR: A Multimodal Dataset for Two-Wheeler Rider Behavior Understanding](https://arxiv.org/html/2605.22550v1). arXiv 2605.22550.
4. Paturkar, V. A., Gangisetty, S., Jawahar, C. V. (2026). [MotoVerse: A Benchmark for Predictive Perception of Motorized Two-Wheelers in Dense Unstructured Traffic](https://arxiv.org/abs/2611.06007). arXiv 2611.06007.
5. Ghorbani, F., Hym, A., Elhenawy, M., Rakotonirainy, A. (2026). [Towards AI-Assisted Motorcycle Safety: Multi-Modal Video Analysis for Hazard Detection and Contextual Risk Assessment](https://doi.org/10.3390/vehicles8020039). Vehicles 8(2), 39.
6. Jamee, A. T., et al. (2026). [Real-Time Motorbike Helmet Detection System Using Hybrid Deep Learning Model](https://www.atlantis-press.com/proceedings/idaa-25/126024914). Proceedings of IDAA 2025, Atlantis Press, pp. 581–592.
7. Tahmid, M. M., Noman, M. G. A., Raihan, M. A., Hoque, M. S. (2025). [Differential Analysis Discerned Motorcycle Risk Factors on Traffic Control and Law in Developing Country's Urban Context](https://engrxiv.org/preprint/view/5878). engrXiv preprint.
8. [Nexar Dashcam Collision Prediction Dataset and Challenge](https://arxiv.org/pdf/2503.03848) (2025). arXiv 2503.03848.
9. Yao, Y., et al. (2019). [Unsupervised Traffic Accident Detection in First-Person Videos](https://arxiv.org/html/1903.00618v4). IROS 2019. Introduces A3D.
10. [Deep Learning Advances in Vision-Based Traffic Accident Anticipation: A Comprehensive Review of Methods, Datasets, and Future Directions](https://arxiv.org/pdf/2505.07611) (2025). arXiv 2505.07611. Source of the DAD collision-type breakdown.
