import os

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
RECENT_POOLING_WINDOWS = (60, 30)  # samples on the 1 hz context grid
USE_ENGINEERED_FEATURES = True
FEATURE_EMBEDDING_DIM = 8
DIM_EMBEDDING = (STATIC_EMBEDDING_DIM + DYNAMIC_EMBEDDING_DIM
                 + (FEATURE_EMBEDDING_DIM if USE_ENGINEERED_FEATURES else 0))

# ode solver
ODE_STEP_SIZE = 0.5
USE_BIEXPONENTIAL_DEMAND = True

# loss function
LAMBDA_EMBEDDING = 0.001
LAMBDA_BIAS = 0.5
# select the loss experiment without changing the architecture
LOSS_EXPERIMENT = os.environ.get('HRR_EXPERIMENT', 'v5.5a').lower()
LOSS_EXPERIMENTS = {
    'v5.6': (0.5, 0.5),  # v5.5ab plus early recovery
    'v5.5a': (0.5, 0.0),
    'v5.5b': (0.0, 0.5),
    'v5.5ab': (0.5, 0.5),
    'v5.3_control': (0.0, 0.0),
}
if LOSS_EXPERIMENT not in LOSS_EXPERIMENTS:
    raise ValueError(f'unknown HRR_EXPERIMENT: {LOSS_EXPERIMENT}')
LAMBDA_DYNAMICS, LAMBDA_HRR = LOSS_EXPERIMENTS[LOSS_EXPERIMENT]
DYNAMICS_HUBER_DELTA = 5.0  # bpm of change over the reference 10 s interval
DYNAMICS_SCALES = (10, 20, 30)  # seconds
DYNAMICS_TOLERANCE = 2.0  # seconds
DYNAMICS_REFERENCE_INTERVAL = 10.0  # seconds
HRR_TIMES = (60, 120)  # seconds
HRR_TOLERANCE = 5.0
EARLY_TIMES = (5, 10, 15)
EARLY_TOLERANCE = 1.0
LAMBDA_EARLY = 0.5 if LOSS_EXPERIMENT == 'v5.6' else 0.0  # seconds

# Optional training changes. Validation retains its fixed objective.
USE_RELATIVE_INTENSITY = True  # requires USE_ENGINEERED_FEATURES
USE_ADAPTIVE_TIME_WEIGHTS = True
USE_PARAMETER_REGULARIZATION = True
TIME_BIN_ENDS = (15., 30., 60., 90., 120., 180.)
PARAMETER_REG_WEIGHT = 0.5
OFFSET_STD_FLOOR = 2.0  # bpm, exploratory
LOG_TAU_STD_FLOOR = 0.1  # dimensionless, exploratory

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
