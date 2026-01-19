# mock_data.py
PAPERS = [
    {
        "paper_id": "P1",
        "title": "Attention Is All You Need",
        "authors": ["Vaswani et al."],
        "year": 2017,
        "text": """
Abstract
We propose the Transformer, a model architecture relying entirely on attention mechanisms.
Introduction
Sequence transduction models typically use recurrent or convolutional neural networks.
Methodology
We replace recurrence with multi-head self-attention and positional encodings.
Results
On WMT translation tasks, Transformers achieve state-of-the-art performance.
Conclusion
Attention-based models can outperform RNNs with improved parallelization.

References
Vaswani, A. et al. (2017) Attention Is All You Need.
Bahdanau, D. et al. (2015) Neural Machine Translation by Jointly Learning to Align and Translate.
""".strip(),
    },
    {
        "paper_id": "P2",
        "title": "Long Short-Term Memory",
        "authors": ["Hochreiter & Schmidhuber"],
        "year": 1997,
        "text": """
Abstract
We introduce LSTM, a recurrent architecture that addresses vanishing gradients.
Introduction
Standard RNNs struggle with long-term dependencies.
Methodology
Memory cells and gating mechanisms regulate information flow through time.
Results
LSTMs learn tasks with long-range temporal structure better than vanilla RNNs.
Conclusion
Gated recurrence improves stability for sequential learning.

References
Hochreiter, S. & Schmidhuber, J. (1997) Long Short-Term Memory.
""".strip(),
    },
    {
        "paper_id": "P3",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
        "authors": ["Devlin et al."],
        "year": 2018,
        "text": """
Abstract
We propose BERT for language understanding via masked language modeling and NSP.
Introduction
Pre-training deep bidirectional representations can improve many NLP tasks.
Methodology
We pre-train Transformer encoders with MLM + Next Sentence Prediction.
Results
BERT achieves strong results on GLUE and SQuAD.
Conclusion
Bidirectional pretraining yields transferable representations.

References
Devlin, J. et al. (2018) BERT: Pre-training of Deep Bidirectional Transformers.
Vaswani, A. et al. (2017) Attention Is All You Need.
""".strip(),
    },
]
