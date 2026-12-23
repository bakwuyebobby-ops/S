class SConfig:
    MODEL_NAME = "S Foundation Model"
    PHASE = 7

    # Architecture
    VOCAB_SIZE = 1000
    HIDDEN_SIZE = 1000000
    NUM_HEADS = 1000
    NUM_LAYERS = 1000
    HEAD_DIM = 1000

    # Context and feedforward
    CONTEXT_LENGTH = 1000000000
    FFN_SIZE = 1000000000

    # Activation
    ACTIVATION = "gelu"
    DROPOUT = 0.0

    # Official parameter target
    TARGET_PARAMETERS = 2005001011002000000

    # Checkpoint settings
    CHECKPOINT_PATH = "checkpoint.json"

    # Model status
    TRAINING_STARTED = False

    @classmethod
    def display(cls):
        print("=" * 45)
        print("S FOUNDATION MODEL")
        print("=" * 45)

        print("Phase:", cls.PHASE)
        print("Vocabulary:", cls.VOCAB_SIZE)
        print("Hidden size:", cls.HIDDEN_SIZE)
        print("Attention heads:", cls.NUM_HEADS)
        print("Transformer layers:", cls.NUM_LAYERS)
        print("Head dimension:", cls.HEAD_DIM)
        print("Context length:", cls.CONTEXT_LENGTH)
        print("FFN size:", cls.FFN_SIZE)
        print("Activation:", cls.ACTIVATION)
        print("Dropout:", cls.DROPOUT)
        print("Target parameters:", cls.TARGET_PARAMETERS)
        print("Training started:", cls.TRAINING_STARTED)

        print("=" * 45)


if __name__ == "__main__":
    SConfig.display()