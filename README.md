# Dialogue Summarization with Transformer Models

This project explores **abstractive dialogue summarization** using transformer-based models on the SAMSum dataset. The goal is to develop a system that helps users efficiently catch up on missed conversations in messaging platforms by generating concise summaries.

---

## Problem Statement and Business Context

In today's world of constant digital communication, group chats are central to how people interact. However, high-volume conversations can be overwhelming, and users who step away from chats often struggle to catch up.

**Business Need**: Build a summarization system that generates concise overviews of group conversations, reducing cognitive overload and improving user experience.

**Use Case**: Messaging platforms like WhatsApp, Slack, or Messenger could integrate this tool to let users "catch up" quickly without scrolling through lengthy backlogs.

---

## Technical Approach and Methodology

This project compares two transformer architectures:

- **BERT2BERT encoder–decoder**: A fine-tuned BERT-based model trained using teacher forcing to generate structured and faithful summaries.
- **GPT-style autoregressive models**: DistilGPT-2 and other prompting-based generative models tested without fine-tuning.

### Dataset:
- **SAMSum Dataset**: ~16,000 realistic dialogues with human-written summaries.
  - Training: 14,700
  - Validation: 818
  - Test: 819

### Workflow:
1. **EDA**: Message length versus summary length, summary compression ratio.
2. **Tokenization**: Hugging Face tokenizers for BERT and GPT models.
3. **Training**: BERT2BERT trained on training/validation splits with early stopping and beam search generation.
4. **Evaluation**: ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum metrics + qualitative review.

---

## Results and Evaluation

### Quantitative:
- **BERT2BERT** outperformed GPT baselines across all ROUGE metrics.
- Key metric:
  - ROUGE-Lsum (BERT): *Significantly higher*, matching or exceeding strong baselines.

### Qualitative:
- BERT summaries were more factually grounded.
- GPT-style models produced more fluent but often less accurate summaries.

Performance highlights were visualized in the notebook, and model checkpoints were saved locally for reproducibility.

---

## Limitations and Future Work

### Limitations:
- GPT models were not fine-tuned due to resource constraints.
- ROUGE scores don’t fully capture semantic quality or readability.
- SAMSum’s limited domain (messenger-style) may not generalize to professional dialogues.

### Future Directions:
- Fine-tune larger models like **BART-Large**, **LongT5**, or **Flan-T5 XXL** for improved performance.
- Integrate **retrieval-augmented generation** (RAG) for grounded summarization in longer context windows.


---

## 📚 References

- [SAMSum Dataset (Hugging Face)](https://huggingface.co/datasets/samsum)
- [ROUGE Metric](https://aclanthology.org/W04-1013/)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [GPT-2: Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Hugging Face Transformers Library](https://github.com/huggingface/transformers)

---

## Reproducibility Notes

To run the model locally, ensure colab cell blocks to save, zip and download files run in the notebook:

```python
from transformers import BertTokenizer, EncoderDecoderModel

model = EncoderDecoderModel.from_pretrained("./bert2bert_dialogue_summarizer")
tokenizer = BertTokenizer.from_pretrained("./bert2bert_dialogue_summarizer")
```

Summarize example dialogue:

```python
inputs = tokenizer("Hey, did you finish the report?", return_tensors="pt", truncation=True)
summary_ids = model.generate(**inputs)
print(tokenizer.decode(summary_ids[0], skip_special_tokens=True))
```