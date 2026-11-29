from collections import Counter

from utils import call_llm, normalize_answer


def compute_scores(
    prediction: str,
    ground_truth: str,
) -> tuple[int, float, float, float]:
    """Compute exact match, token F1, precision, and recall."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    exact_match = int(normalized_prediction == normalized_ground_truth)
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()

    if not prediction_tokens or not ground_truth_tokens:
        return exact_match, 0.0, 0.0, 0.0

    common_tokens = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    matching_token_count = sum(common_tokens.values())
    precision = matching_token_count / len(prediction_tokens)
    recall = matching_token_count / len(ground_truth_tokens)
    f1 = (
        0.0
        if precision + recall == 0
        else 2 * precision * recall / (precision + recall)
    )
    return exact_match, f1, precision, recall


def llm_as_judge(question, generated_answer, ground_truth, model):
    prompt = f"""
    You are an evaluator for a question-answering system.
    Your task is to determine if the "generated answer" is a correct response to the "question" given the "ground truth answer".
    The generated answer should be considered correct if it matches the ground truth, is a directly equivalent alternative, or provides an accurate, more complete version of the ground truth.
    Respond with "yes" or "no".

    Examples:

    Question: Were Scott Derrickson and Ed Wood of the same nationality?
    Generated Answer: Yes
    Ground Truth Answer: yes
    Is the generated answer correct? (yes/no)
    yes

    Question: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?
    Generated Answer: None
    Ground Truth Answer: Chief of Protocol
    Is the generated answer correct? (yes/no)
    no

    Question: The football manager who recruited David Beckham managed Manchester United during what timeframe?
    Generated Answer: 1986 to 2013
    Ground Truth Answer: from 1986 to 2013
    Is the generated answer correct? (yes/no)
    yes

    Question: What song was created by the group consisting of Jeffrey Jey, Maurizio Lobina and Gabry Ponte and released on 15 January 1999?
    Generated Answer: Blue (Da Ba Dee)
    Ground Truth Answer: Blue
    Is the generated answer correct? (yes/no)
    yes

    Question: {question}
    Generated Answer: {generated_answer}
    Ground Truth Answer: {ground_truth}
    Is the generated answer correct? (yes/no)
    """
    response, _ = call_llm(prompt, model, temperature=0.7)
    if response:
        return response.strip().lower()
    return "error"
