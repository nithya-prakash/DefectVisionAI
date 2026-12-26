# One inspection result per camera frame, published by the defect_inspector node.
std_msgs/Header header      # stamp and frame_id copied from the input image, so a result can be matched to its frame
string predicted_class      # good, bent, color, flip or scratch; empty if the frame could not be inspected
float32 confidence          # temperature-scaled softmax probability of predicted_class; NaN if not inspected
bool needs_human_review     # confidence below the review threshold; always true when error is set (fail-closed)
float32 anomaly_score       # PatchCore-lite image score (higher = more anomalous); NaN if unavailable
string model_version
float32 processing_ms       # image conversion + inference inside the node
string error                # empty on success, otherwise why the frame was not inspected
