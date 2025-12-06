# VathosModel Documentation

## Overview

_VathosModels_ & _SequenceModels_ are the two main classes of Vathos.blocks. With them you can easily create a fully working Sequence Model model.

---

## VathosModel

`VathosModel` is the base class that provides training utilities, loss tracking, metrics management, and automatic checkpointing functionality.

### Inheritance

```python
class VathosModel(Layer)
```

### Attributes

#### Loss Tracking
- **`_losses`** (list): Stores all loss values recorded during training
- **`_losses_dict`** (dict): Maps step numbers to loss values
- **`_losses_per_epoch`** (list): Average loss for each completed epoch
- **`_losses_per_epoch_dict`** (dict): Maps step numbers to epoch-averaged losses
- **`_losses_this_epoch`** (list): Temporary storage for losses in the current epoch

#### Metrics Tracking
- **`_metrics`** (dict): All metrics recorded across training
- **`_metrics_this_epoch`** (dict): Metrics for the current epoch
- **`_metrics_per_epoch`** (dict): Average metrics per completed epoch

#### Training State
- **`steps`** (int): Total number of training steps completed
- **`steps_per_epoch`** (int): Number of steps per epoch
- **`epochs`** (int): Number of completed epochs
- **`checkpoints`** (int): Number of checkpoints saved

#### Autosave Settings
- **`autosave`** (bool): Whether to automatically save checkpoints (default: `True`)
- **`autosave_overwrite`** (int): Whether to overwrite checkpoints (default: `0`)
- **`best_loss`** (float): Best loss achieved so far (default: `inf`)

### Methods

#### `flag_not_training()`
Checks if the model is in training mode and flags if not.

#### `register_loss(loss: float)`
Registers a loss value for the current training step.

**Parameters:**
- `loss` (float): The loss value to register

**Side effects:**
- Appends loss to tracking lists
- Increments step counter

#### `get_last_loss() -> float`
Returns the most recently registered loss value.

**Returns:**
- float: The last recorded loss

#### `get_mean_loss(epoch: bool = True) -> float`
Calculates the mean loss.

**Parameters:**
- `epoch` (bool): If `True`, returns mean for current epoch; if `False`, returns overall mean

**Returns:**
- float: The calculated mean loss

#### `register_metrics(metrics: dict)`
Registers a dictionary of metrics for the current step.

**Parameters:**
- `metrics` (dict): Dictionary mapping metric names to values

**Notes:**
- Automatically initializes tracking for new metrics
- Flags when a new metric is encountered

#### `register_epoch()`
Finalizes the current epoch and performs end-of-epoch operations.

**Side effects:**
- Increments epoch counter
- Calculates and stores epoch-averaged losses and metrics
- Clears current epoch tracking
- Triggers autosave if current loss is better than best loss

#### `save_state_dict(path: str)`
Saves the model's state dictionary to disk.

**Parameters:**
- `path` (str): File path where the state dictionary will be saved

#### `plot_losses()`
Generates a matplotlib plot showing loss progression over training steps and epochs.

**Plot features:**
- Step-by-step losses (thin line)
- Epoch-averaged losses (thick line)
- Labeled axes and title

---

## SequenceModel

`SequenceModel` is a flexible sequence modeling architecture that extends `VathosModel`. It provides a configurable transformer-like model with customizable components.

### Inheritance

```python
class SequenceModel(VathosModel)
```

### Constructor

```python
def __init__(
    self,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    max_len: int = 1024,
    pos_encoder: bool | None | Layer | nn.Module = None,
    embedder = Embedder,
    embedder_args: dict = None,
    unembedder = UnbiasedLinear,
    channel_mixer = MLP,
    spatial_mixer: Layer | nn.Module = MultiheadAttentionMixer,
    channel_args: dict = None,
    spatial_args: dict = None,
    rope: bool = False,
    name: str = '',
    pad: str = 'none',
    baseblock = Block1d,
    baseblock_args = None,
    dropout: float = 0.1
)
```

### Parameters

#### Required Parameters
- **`vocab_size`** (int): Size of the vocabulary
- **`d_model`** (int): Dimension of the model embeddings
- **`n_layers`** (int): Number of transformer blocks

#### Optional Parameters
- **`max_len`** (int, default=1024): Maximum sequence length
- **`pos_encoder`** (bool | None | Layer | nn.Module, default=None): Positional encoding strategy
  - `True`: Uses sinusoidal positional encoding
  - `False` or `None`: No positional encoding
  - Custom Layer/Module: Uses provided encoder
- **`embedder`** (class, default=Embedder): Token embedding layer class
- **`embedder_args`** (dict, default=None): Arguments for embedder initialization
- **`unembedder`** (class, default=UnbiasedLinear): Output projection layer class
- **`channel_mixer`** (class, default=MLP): Feed-forward network class
- **`spatial_mixer`** (Layer | nn.Module, default=MultiheadAttentionMixer): Attention mechanism class
- **`channel_args`** (dict, default=None): Arguments for channel mixer
  - Default: `{"expand": 2, "activation": nn.GELU, "depth": 2}`
- **`spatial_args`** (dict, default=None): Arguments for spatial mixer
  - Default: `{"causal": True, "n_heads": 8, "rope": rope}`
- **`rope`** (bool, default=False): Whether to use Rotary Position Embeddings (RoPE)
- **`name`** (str, default=''): Model name for checkpointing
- **`pad`** (str, default='none'): Padding strategy ('none' or 'sqrt')
- **`baseblock`** (class, default=Block1d): Base block architecture
- **`baseblock_args`** (dict, default=None): Arguments for base block initialization
- **`dropout`** (float, default=0.1): Dropout probability

### Attributes

#### Architecture Components
- **`embedder`**: Token embedding layer
- **`pos_encoder`**: Positional encoding layer
- **`blocks`** (nn.ModuleList): Stack of transformer blocks
- **`norm`** (nn.LayerNorm): Final layer normalization
- **`unembedder`**: Output projection layer

#### Configuration
- **`vocab_size`**, **`max_len`**, **`d_model`**, **`n_layers`**: Model dimensions
- **`embed_scale`**: Embedding scaling factor (√d_model)
- **`pad`**: Padding strategy

#### Complexity Tracking
- **`embedder_complexity`**: Big-O complexity of embedder
- **`unembedder_complexity`**: Big-O complexity of unembedder
- **`spatial_complexity`**: Big-O complexity of spatial mixer
- **`channel_complexity`**: Big-O complexity of channel mixer

### Methods

#### `forward(x: torch.LongTensor, unembed: bool = True) -> torch.Tensor`
Forward pass through the model.

**Parameters:**
- `x` (torch.LongTensor): Input token indices of shape `(batch_size, sequence_length)`
- `unembed` (bool, default=True): Whether to apply the unembedding layer

**Returns:**
- torch.Tensor: Output logits of shape `(batch_size, sequence_length, vocab_size)`

**Process:**
1. Token embedding with scaling
2. Positional encoding
3. Optional padding (if `pad='sqrt'`)
4. Sequential block processing
5. Optional unembedding

#### `insert_block(idx: int, module)`
Inserts a block at a specific position in the block stack.

**Parameters:**
- `idx` (int): Index where the block should be inserted
- `module`: The block module to insert

#### `append(module)`
Appends a block to the end of the block stack.

**Parameters:**
- `module`: The block module to append

#### `generate(prompt, max_length=512, temperature=0.8, top_p=0.9, device='cpu') -> torch.Tensor`
Generates text autoregressively using nucleus (top-p) sampling.

**Parameters:**
- **`prompt`** (torch.Tensor): Input token sequence of shape `(1, L)` or `(L,)`
- **`max_length`** (int, default=512): Maximum number of tokens to generate
- **`temperature`** (float, default=0.8): Sampling temperature (higher = more random)
- **`top_p`** (float, default=0.9): Nucleus sampling threshold
- **`device`** (str, default='cpu'): Device for generation

**Returns:**
- torch.Tensor: Generated sequence including the prompt

**Features:**
- Uses top-p (nucleus) sampling
- Stops generation when token 0 is sampled
- Runs in evaluation mode with no gradient tracking

#### `summary()`
Prints a detailed summary of the model architecture and complexity.

**Output includes:**
- Model dimensions
- Component types and their arguments
- Computational complexity for each component
- Total parameter count
- Trainable parameter count
- Combined computational complexity

### Weight Initialization

The model uses GPT-style weight initialization:
- Embeddings initialized with normal distribution (std=0.02)
- Linear layers initialized with normal distribution (std=0.02)
- LayerNorm weights set to 1, biases to 0
- Residual projection layers scaled by depth factor: `(2 * n_layers)^(-0.5)`

---

## Usage Examples

### Basic Model Creation

```python
model = SequenceModel(
    vocab_size=50257,
    d_model=768,
    n_layers=12,
    max_len=1024,
    name='my_transformer'
)
```

### Custom Architecture

```python
model = SequenceModel(
    vocab_size=32000,
    d_model=512,
    n_layers=6,
    spatial_mixer=CustomAttention,
    spatial_args={'n_heads': 8, 'dropout': 0.1},
    channel_mixer=CustomFFN,
    channel_args={'expand': 4},
    rope=True
)
```

### Training Loop

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        loss = model.forward(batch)
        model.register_loss(loss.item())
        # ... backpropagation ...
    
    model.register_epoch()
```

### Text Generation

```python
prompt = torch.tensor([[1, 2, 3, 4]])  # Token IDs
generated = model.generate(
    prompt, 
    max_length=100,
    temperature=0.9,
    top_p=0.95
)
```

---

## Notes

- The `rope` parameter only works with `MultiheadAttentionMixer`
- Autosave triggers when epoch loss improves over `best_loss`
- Padding mode `'sqrt'` pads sequences to the nearest perfect square
- Generation stops early if token 0 (typically EOS) is sampled