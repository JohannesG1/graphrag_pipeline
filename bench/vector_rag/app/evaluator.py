from collections import Counter
from utils import normalize_answer, call_llm
from functools import lru_cache
from sentence_transformers import CrossEncoder

def compute_scores(prediction, ground_truth):
    """Computes EM, F1, Precision, and Recall."""
    norm_prediction = normalize_answer(prediction)
    norm_ground_truth = normalize_answer(ground_truth)
    
    em = int(norm_prediction == norm_ground_truth)
    
    prediction_tokens = norm_prediction.split()
    ground_truth_tokens = norm_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    if len(ground_truth_tokens) == 0:
        return em, 0.0, 0.0, 0.0
        
    if len(prediction_tokens) == 0:
        return em, 0.0, 0.0, 0.0

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (2 * precision * recall) / (precision + recall)
        
    return em, f1, precision, recall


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
    response, _ = call_llm(prompt, model)
    if response:
        return response.strip().lower()
    return "error"


@lru_cache(maxsize=1)
def get_semantic_similarity_model():
    return CrossEncoder("cross-encoder/stsb-roberta-large")


def semantic_answer_similarity(prediction: str, ground_truth: str) -> float:
    """
    Returns a continuous semantic similarity score in [0, 1].

    This captures aliases and paraphrases better than token F1, but it is
    not itself a correctness metric.
    """
    if not prediction or not ground_truth:
        return 0.0

    model = get_semantic_similarity_model()
    score = model.predict([(prediction.strip(), ground_truth.strip())])[0]

    return max(0.0, min(1.0, float(score)))