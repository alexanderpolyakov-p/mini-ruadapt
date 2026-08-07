import sentencepiece as spm
from paths import DATA, ART

spm.SentencePieceTrainer.train(
    input = str(DATA / 'tok.txt'),
    model_prefix = str(ART / 'ru_tok'),
    vocab_size = 16_000,
    model_type = 'unigram',
    character_coverage=0.9995,
    input_sentence_size=2_000_000,
    shuffle_input_sentence=True,
)