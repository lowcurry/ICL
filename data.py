# data.py
from typing import Dict


INSTRUCTIONS: Dict[str, str] = {
    'qqp': 'Given two question pairs do text classification based on whether they are duplicates or not. The questions are mined from the popular online discussion forum Quora. As duplicate quetion might be present on Quora, the task is to label two identical questions as "duplicate" if they ask the same query else label the pair as "not duplicate".',
    'commonsense_qa': 'The following task relates to commonsense reasoning. It consists of a question that can be easily solved using logical abilities and reasoning, a set of five options  "A.", "B.", "C.", "D." and "E." are also provided along with the question, one of these options answers the question logically. Use your reasoning ability to select the most appropriate answer from the provided choices "A.", "B.", "C.", "D." and "E." and assign these choices (i.e  "A.", "B.", "C.", "D." and "E.") as the label',
    'ARC-Easy': 'Given a question answering task from the 3rd to 9th-grade science exam. The question contains four options "A.", "B.", "C." and "D." Select the most appropriate choice that answers the question',
    'race': 'Given a reading comprehension type question-answering from an english exam for school students. You are given a context and multiple choice question containing four options "A.", "B.", "C." and "D.". The question is answerable from the comprehension. Based on the question, the option and the context select the most appropriate answer from the provided choices "A.", "B.", "C." and "D.".',
    'sst2': 'Given a movie review do text classification, based on the sentiment conveyed by the review label it as "positive" or "negative"',
    'medmcqa': 'Given a multiple choice question containing four options "A.", "B.", "C." and "D." from a medical entrance exam. The question is related to a sub-field of medical science like Microbiology, Radiology, Ophthalmology, Surgery, Human anatomy, etc. Based on the question, the option and your knowledge of the medical field select the most appropriate answer from the provided choices "A.", "B.", "C.", "D.".',
    'sciq': 'Given a question from a scientific exam about Physics, Chemistry, and Biology, among others. The question is in multiple choice format with four answer options "A.", "B.", "C." and "D.". Using your knowledge about the scientific fields answer the question and provide the label "A", "B", "C" and "D" as answer',
    'ARC-Challenge': 'Given a question answering task from the 3rd to 9th-grade science exam. The question contains four options "A.", "B.", "C." and "D." Select the most appropriate choice that answers the question',
    'social_i_qa': 'Given an action as the context and a related question, you are to answer the question based on the context using your social intelligence. The question is of multiple choice form with three options "A", "B" and "C". Select the most appropriate answer from the provided choices "A", "B" and "C".',
    'financial_phrasebank': 'Given a sentence mined from a financial news article, you are to determine the sentiment polarity of the sentence. The task deals with financial sentiment analysis. Based on the sentiment conveyed by the sentence, label the sentence as "negative", "positive" or "neutral"',
}


class Prompt:
    def __init__(self):
        self.prompt_temps_dic_without_def = {
            '002': 'Question 1: {} \nQuestion 2: {} \nLabel:',
            '003': 'Context: {} \nQuestion: {} \nAnswer:',
            '004': 'Sentence: {} \nLabel:',
            '005': 'Question: {} \nAnswer:',
        }

    def get_input_data_without_def(self, data, prompt_id):
        prompt = self.prompt_temps_dic_without_def[prompt_id]
        if prompt_id in {'004', '005'}:
            return prompt.format(data['sentence'])
        if prompt_id == '003':
            return prompt.format(data['context'], data['sentence'])
        if prompt_id == '002':
            return prompt.format(data['sentence1'], data['sentence2'])
        raise ValueError(f'Unsupported prompt_id: {prompt_id}')


def get_instruction(dataset_name: str) -> str:
    if dataset_name not in INSTRUCTIONS:
        raise ValueError(f'Unsupported dataset_name: {dataset_name}')
    return INSTRUCTIONS[dataset_name]