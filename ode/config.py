# changing hyperparameters without touching the modules directly

# reproducibility
RANDOM_SEED = 42

# data configuration
SAMPLING_INTERVAL = 1.0
STATIC_INPUT_DIM = 4
DYNAMIC_INPUT_DIM = 2

# static encoder
STATIC_EMBEDDING_DIM = 8

# dynamic encoder
DYNAMIC_EMBEDDING_DIM = 8
CNN_CHANNELS = (16, 16, 32, 32, 32, 32)
KERNEL_SIZE = 6

# total embedding
DIM_EMBEDDING = (
    STATIC_EMBEDDING_DIM
    + DYNAMIC_EMBEDDING_DIM
)

# ode solver
ODE_STEP_SIZE = 0.5

# loss function
LAMBDA_EMBEDDING = 0.001

# training
LEARNING_RATE = 0.0003
LR_GAMMA = 0.5
LR_PATIENCE = 5

NUM_EPOCHS = 100
PATIENCE = 20

BATCH_SIZE = 16

# dataset split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15