def trajectory_accuracy(predicted, target):
    if not target or len(predicted) != len(target):
        raise ValueError("Sequences must be nonempty and equally sized")
    return sum(int(a == b) for a, b in zip(predicted, target))/len(target)


def lcs_ratio(predicted, target):
    if not target or len(predicted) != len(target):
        raise ValueError("Sequences must be nonempty and equally sized")
    previous = [0]*(len(target)+1)
    for left in predicted:
        current = [0]
        for j, right in enumerate(target, 1):
            current.append(previous[j-1]+1 if left == right else max(previous[j], current[-1]))
        previous = current
    return previous[-1]/len(target)


def true_candidate_rejection_rate(kept, target):
    if not target or len(kept) != len(target):
        raise ValueError("Kept sets and targets must be nonempty and equally sized")
    return sum(int(r not in k) for k, r in zip(kept, target))/len(target)
