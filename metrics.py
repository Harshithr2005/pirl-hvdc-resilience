def compute_metrics(detection_flags, attack_start_index):
    TP = 0
    FP = 0
    FN = 0

    for i, flag in enumerate(detection_flags):
        if i >= attack_start_index:
            if flag:
                TP += 1
            else:
                FN += 1
        else:
            if flag:
                FP += 1

    accuracy = TP / (TP + FN + FP + 1e-6)

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "Accuracy": accuracy
    }