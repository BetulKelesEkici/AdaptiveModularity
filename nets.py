""" 
[1] - Neural Message Passing for Quantum Chemistry - J. Gilmer et al. - ICML - 2017.
      https://arxiv.org/pdf/1704.01212.pdf
[2] - Deep Reinforcement Learning meets Graph Neural Networks: exploring a routing 
      optimization use case - P. Almasan et al. - Computer Communications - 2022.
      https://arxiv.org/pdf/1910.07421.pdf
[3] - Graph Attention Networks - P. Velickovic, G. Cucurull, A. Casanova, A. Romero, 
      P. Lio, Y. Bengio - ICLR - 2018. https://arxiv.org/pdf/1710.10903.pdf
[4] - Semi-Supervised Classification with Graph Convolutional Networks - T. N. Kipf, 
      M. Welling - ICLR - 2017. https://arxiv.org/pdf/1609.02907.pdf
[5] - Attention Is All You Need - Vaswani, Jones, Shazeer, Parmar,
      Uszkoreit, Gomez, Kaiser - Google Brain/Research, U Toronto - 2017.
      https://arxiv.org/pdf/1706.03762.pdf
[6] - Stabilizing Transformers for Reinforcement Learning - E. Parisotto
      et al. - DeepMind - 2019. https://arxiv.org/pdf/1910.06764.pdf
[7] - Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.
      Z. Dai, Z. Yang, et al. - Carnegie Mellon U - 2019.
      https://www.aclweb.org/anthology/P19-1285.pdf
[8] - FeaStNet: Feature-Steered Graph Convolutions for 3D Shape Analysis.
      N. Verma, E. Boyer, J. Verbeek - University of Grenoble Alpes - 2018.
      https://arxiv.org/pdf/1706.05206.pdf 
"""


import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Discrete, MultiDiscrete
import tree
from typing import Optional, Union, Tuple, Dict

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.algorithms.sac.sac_torch_model import SACTorchModel
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.policy.view_requirement import ViewRequirement
from ray.rllib.models.modelv2 import restore_original_dimensions
from ray.rllib.utils.annotations import override
from ray.rllib.utils.spaces.space_utils import get_base_struct_from_space
from ray.rllib.utils.torch_utils import flatten_inputs_to_1d_tensor, one_hot
from ray.rllib.utils.typing import ModelConfigDict, TensorType, List
from ray.rllib.utils.deprecation import deprecation_warning
from ray.util import log_once
from ray.rllib.utils.framework import TensorType, try_import_torch
torch, nn = try_import_torch()
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv, FeaStConv
from torch_geometric.nn import MLP
from torch_geometric.nn.aggr import MeanAggregation
from torch_geometric.nn.norm import BatchNorm
from torch_geometric.data import Data, Batch


class MLPActorModel(TorchModelV2, nn.Module):

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a MLPActorModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the MLP.
                num_layers: The number of layers (including input and output layers) in the MLP.
        """
        self.input_dim = obs_space.shape[-1]
        self.output_dim = 2 * action_space.shape[-1]
        self.hidden_dim = model_config.get("hidden_dim", 256)
        self.num_layers = model_config.get("num_layers", 3)

        # MLP block
        self.relu = nn.ReLU()
        self.mlp = MLP(in_channels=self.input_dim, hidden_channels=self.hidden_dim, 
                       out_channels=self.output_dim, num_layers=self.num_layers, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        data = input_dict['obs']
        x = self.mlp(data)
        # mean, logits = torch.chunk(x, 2, dim=-1)
        # mean = F.tanh(mean)
        # logits = torch.mul(F.sigmoid(logits), -2)
        # out = torch.cat((mean, logits), dim=-1)
        # x = F.tanh(x)
        return x, state

class MLPQModel(TorchModelV2, nn.Module):

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a MLPQModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the MLP.
                num_layers: The number of layers (including input and output layers) in the MLP.
        """
        self.input_dim = obs_space.shape[-1]
        self.output_dim = 1
        self.hidden_dim = model_config.get("hidden_dim", 256)
        self.num_layers = model_config.get("num_layers", 3)

        # MLP block
        self.relu = nn.ReLU()
        self.mlp = MLP(in_channels=self.input_dim, hidden_channels=self.hidden_dim, 
                       out_channels=self.output_dim, num_layers=self.num_layers, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        data = input_dict['obs']
        x = self.mlp(data)
        return x, state


# Graph Convolutional Network (GCN) model
class GCN(nn.Module):
    """A graph convolutional net Model described in [4].
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers: int =3):
        super(GCN, self).__init__()
        
        assert num_layers >= 2, "Number of layers must be at least 2."
        
        self.layers = nn.ModuleList()
        self.layers.append(GCNConv(input_dim, hidden_dim))  # input layer
        for _ in range(num_layers - 2):
            self.layers.append(GCNConv(hidden_dim, hidden_dim))  # add hidden layers
        self.layers.append(GCNConv(hidden_dim, output_dim))  # output layer

        # self.bn = BatchNorm(in_channels=hidden_dim)  # batch normalization

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            # apply activation and dropout to all but the last layer
            if i < len(self.layers) - 1:
                # x = self.bn(x)
                x = F.relu(x)
                x = F.dropout(x, p=0.1, training=self.training)
        return x

class GCNActorModel(TorchModelV2, nn.Module):
    """ The GCNActorModel integrates the Graph Convolutional Network (GCN) [4] 
    into RLlib's TorchModelV2. It processes input graph data to produce embeddings, which 
    are then used to inform RL agent actions. The actions are means and stds for a squashed
    Gaussian distribution over the action space.
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a GCNActorModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the GCN.
                num_layers: The number of layers (including input and output layers) in the GCN.
        """
        # self.original_space = obs_space.original_space if hasattr(obs_space, "original_space") else obs_space
        self.input_dim = 3
        self.num_nodes = 200
        self.output_dim = 2 * action_space.shape[-1]
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)

        # GCN block
        self.gcn = GCN(self.input_dim, self.hidden_dim, self.hidden_dim, 
                       self.num_layers)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU()
        self.mlp = MLP(in_channels=self.hidden_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data = input_dict['obs']
        nodes, _, edge_links = self.preprocess_data(data)
        nodes, edge_links = nodes.to(torch.float32), edge_links.to(torch.long)
        # build torch geometric Data object
        data_list = [Data(x=nodes[i,:,:], edge_index=edge_links[i,:,:]) for i in range(nodes.shape[0])]
        data_batch = Batch.from_data_list(data_list=data_list)
        # forward propagation
        x = self.gcn(data_batch.x, data_batch.edge_index) 
        x = torch.stack(torch.split(x, self.num_nodes, dim=0))
        x = self.mean_pool(x, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        x = torch.squeeze(x, dim=1)
        x = self.mlp(x)
        # x = F.tanh(x)
        return x, state
    
    def preprocess_data(self, data):
        # input data of shape (batch, max_num_nodes, max_num_features)
        raw_nodes, edges, raw_edge_links = torch.split(data, self.num_nodes, dim=-2)
        # remove zero padding
        nodes = raw_nodes[:,:,:self.input_dim]
        transposed_edge_links = raw_edge_links[:,:,:2]
        # transpose edge links
        edge_links = transposed_edge_links.permute(0, 2, 1)
        return nodes, edges, edge_links

class GCNQModel(TorchModelV2, nn.Module):
    """ The GCNQModel integrates the Graph Convolutional Network (GCN) [4] 
    into RLlib's TorchModelV2. It processes input graph data to produce embeddings, which 
    are then concatenated to the action to produce q values.
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a GCNQModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the GCN.
                num_layers: The number of layers (including input and output layers) in the GCN.
        """
        self.input_dim = 3
        self.num_nodes = 200
        self.output_dim = 1
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)

        # GCN block
        self.gcn = GCN(self.input_dim, self.hidden_dim, self.hidden_dim, 
                       self.num_layers)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU()
        self.mlp_input_dim = obs_space[1].shape[-1] + self.hidden_dim
        self.mlp = MLP(in_channels=self.mlp_input_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data, action = input_dict['obs']
        nodes, _, edge_links = self.preprocess_data(data)
        nodes, edge_links = nodes.to(torch.float32), edge_links.to(torch.long)
        # build torch geometric Data object
        data_list = [Data(x=nodes[i,:,:], edge_index=edge_links[i,:,:]) for i in range(nodes.shape[0])]
        data_batch = Batch.from_data_list(data_list=data_list)
        # forward propagation
        x = self.gcn(data_batch.x, data_batch.edge_index) 
        x = torch.stack(torch.split(x, self.num_nodes, dim=0))  # split batch graph embeddings 
        x = self.mean_pool(x, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        x = torch.squeeze(x, dim=1)
        x = torch.cat((x, action), dim=-1)  # concatenate actions to graph embeddings
        x = self.mlp(x)
        return x, state
    
    def preprocess_data(self, data):
        # input data of shape (batch, max_num_nodes, max_num_features)
        raw_nodes, edges, raw_edge_links = torch.split(data, self.num_nodes, dim=-2)
        # remove zero padding
        nodes = raw_nodes[:,:,:self.input_dim]
        transposed_edge_links = raw_edge_links[:,:,:2]
        # transpose edge links
        edge_links = transposed_edge_links.permute(0, 2, 1)
        return nodes, edges, edge_links


class GCNPolicyModel(TorchModelV2, nn.Module):
    """ The GCNPolicyModel integrates the Graph Convolutional Network (GCN) [4] 
    into RLlib's TorchModelV2. It processes input graph data to produce embeddings, which 
    are then used to inform RL agent actions. 
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a GCNPolicyModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the GCN.
                num_layers: The number of layers (including input and output layers) in the GCN.
        """
        # self.original_space = obs_space.original_space if hasattr(obs_space, "original_space") else obs_space
        self.input_dim = 22  # 72
        self.num_nodes = 14
        self.output_dim = 2 * action_space.shape[-1]
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)

        # GCN block
        self.gcn = GCN(self.input_dim, self.hidden_dim, self.hidden_dim, 
                       self.num_layers)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU()
        self.mlp = MLP(in_channels=self.hidden_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

        # Value Network
        self.value_mlp = MLP(in_channels=self.hidden_dim, hidden_channels=128, 
                       out_channels=1, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data = input_dict['obs']
        # print(data['nodes'].shape)  # debug
        # print(data['adjacency_matrix'].shape)  # debug

        nodes, adjacency_matrix = data['nodes'], data['adjacency_matrix']

        batch_size = nodes.shape[0]

        # convert sparse adjacency to edges indices links
        # edge_links = adjacency_matrix.to_sparse()._indices()[-2:,:]
        # print(f"edges links {edge_links}")
        # print(f"# edges links {edge_links.shape}")

        nodes, adjacency_matrix = nodes.to(torch.float32), adjacency_matrix.to(torch.long)
        # build torch geometric Data object
        data_list = [Data(x=nodes[i,:,:], 
                    edge_index=adjacency_matrix[i,:,:].to_sparse()._indices()[-2:,:]) 
                    for i in range(batch_size)]
        data_batch = Batch.from_data_list(data_list=data_list)

        # forward propagation
        x = self.gcn(data_batch.x, data_batch.edge_index) 
        x = torch.stack(torch.split(x, self.num_nodes, dim=0))
        x = self.mean_pool(x, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        gnn_embed = torch.squeeze(x, dim=1)
        out = self.mlp(gnn_embed)
        # out = F.tanh(out)

        # update current value
        self._cur_value = torch.squeeze(self.value_mlp(gnn_embed), dim=1)
        
        return out, state
    
    @override(TorchModelV2)
    def value_function(self) -> TensorType:
        assert self._cur_value is not None, "must call forward() first"
        return self._cur_value
    

# Graph Attention Network (GAT) model
class GAT(torch.nn.Module):
    """A graph attention network Model described in [3].
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, heads=1):
        super(GAT, self).__init__()

        assert num_layers >= 2, "Number of layers must be at least 2."

        self.edge_dim = 44

        self.layers = torch.nn.ModuleList()
        # input layer
        self.layers.append(GATv2Conv(input_dim, hidden_dim, heads=heads, 
                                     edge_dim=self.edge_dim, add_self_loops=False, 
                                     concat=True))
        # add hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(GATv2Conv(hidden_dim * heads, hidden_dim, heads=heads, 
                                         edge_dim=self.edge_dim, add_self_loops=False, 
                                         concat=True))
        # output layer
        self.layers.append(GATv2Conv(hidden_dim * heads, output_dim, heads=heads, 
                                     edge_dim=self.edge_dim, add_self_loops=False, 
                                     concat=False))

        # self.bn = BatchNorm(in_channels=hidden_dim)  # batch normalization

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is not None:
            for i, layer in enumerate(self.layers):
                x = layer(x, edge_index, edge_attr)
                # Apply activation and dropout to all but the last layer
                if i < len(self.layers) - 1:
                    # x = self.bn(x)
                    x = F.relu(x)
                    x = F.dropout(x, p=0.1, training=self.training)
            return x
        else:
            for i, layer in enumerate(self.layers):
                x = layer(x, edge_index)
                # Apply activation and dropout to all but the last layer
                if i < len(self.layers) - 1:
                    # x = self.bn(x)
                    x = F.relu(x)
                    x = F.dropout(x, p=0.1, training=self.training)
            return x

class GATActorModel(TorchModelV2, nn.Module):
    """ The GATActorModel integrates the Graph Attention Network (GAT) [3] into RLlib's TorchModelV2.
    It processes input graph data to produce embeddings, which are then used to inform RL agent actions. 
    The actions are means and stds for a squashed Gaussian distribution over the action space.
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a GATActorModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the GAT.
                num_layers: The number of layers (including input and output layers) in the GAT.
                num_heads: The number of attention heads in the GAT layers.
        """
        # self.original_space = obs_space.original_space if hasattr(obs_space, "original_space") else obs_space
        self.input_dim = 3
        self.num_nodes = 200
        self.output_dim = 2 * action_space.shape[-1]
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)
        self.num_heads = model_config.get("num_heads", 1)

        # GAT block
        self.gat = GAT(self.input_dim, self.hidden_dim, self.hidden_dim, 
                       self.num_layers, self.num_heads)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU()
        self.mlp = MLP(in_channels=self.num_heads * self.hidden_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data = input_dict['obs']
        nodes, edges, edge_links = self.preprocess_data(data)
        nodes, edges, edge_links = nodes.to(torch.float32), edges.to(torch.float32), edge_links.to(torch.long)
        # build torch geometric Data object
        data_list = [Data(x=nodes[i,:,:], edge_index=edge_links[i,:,:], edge_attr=edges[i,:,:]) for i in range(nodes.shape[0])]
        data_batch = Batch.from_data_list(data_list=data_list)
        # forward propagation
        x = self.gat(data_batch.x, data_batch.edge_index, data_batch.edge_attr) 
        x = torch.stack(torch.split(x, self.num_nodes, dim=0))
        x = self.mean_pool(x, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        x = torch.squeeze(x, dim=1)
        x = self.mlp(x)
        # x = F.tanh(x)
        return x, state
    
    def preprocess_data(self, data):
        # input data of shape (batch, max_num_nodes, max_num_features)
        raw_nodes, edges, raw_edge_links = torch.split(data, self.num_nodes, dim=-2)
        # remove zero padding
        nodes = raw_nodes[:,:,:self.input_dim]
        transposed_edge_links = raw_edge_links[:,:,:2]
        # transpose edge links
        edge_links = transposed_edge_links.permute(0, 2, 1)
        return nodes, edges, edge_links
    
class GATQModel(TorchModelV2, nn.Module):
    """ The GATQModel integrates the Graph Attention Network (GAT) [3] into RLlib's TorchModelV2.
    It processes input graph data to produce embeddings, which are then concatenated to the action 
    to produce q values.
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a GATQModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the GAT.
                num_layers: The number of layers (including input and output layers) in the GAT.
                num_heads: The number of attention heads in the GAT layers.
        """
        # self.original_space = obs_space.original_space if hasattr(obs_space, "original_space") else obs_space
        self.input_dim = 3
        self.num_nodes = 200
        self.output_dim = 1
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)
        self.num_heads = model_config.get("num_heads", 1)

        # GAT block
        self.gat = GAT(self.input_dim, self.hidden_dim, self.hidden_dim, 
                       self.num_layers, self.num_heads)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU()
        self.mlp_input_dim = obs_space[1].shape[-1] + self.num_heads * self.hidden_dim
        self.mlp = MLP(in_channels=self.mlp_input_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data, action = input_dict['obs']
        nodes, edges, edge_links = self.preprocess_data(data)
        nodes, edges, edge_links = nodes.to(torch.float32), edges.to(torch.float32), edge_links.to(torch.long)
        # build torch geometric Data object
        data_list = [Data(x=nodes[i,:,:], edge_index=edge_links[i,:,:], edge_attr=edges[i,:,:]) for i in range(nodes.shape[0])]
        data_batch = Batch.from_data_list(data_list=data_list)
        # forward propagation
        x = self.gat(data_batch.x, data_batch.edge_index, data_batch.edge_attr) 
        x = torch.stack(torch.split(x, self.num_nodes, dim=0))  # split batch graph embeddings
        x = self.mean_pool(x, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        x = torch.squeeze(x, dim=1)
        x = torch.cat((x, action), dim=-1)  # concatenate actions to graph embeddings
        x = self.mlp(x)
        return x, state
    
    def preprocess_data(self, data):
        # input data of shape (batch, max_num_nodes, max_num_features)
        raw_nodes, edges, raw_edge_links = torch.split(data, self.num_nodes, dim=-2)
        # remove zero padding
        nodes = raw_nodes[:,:,:self.input_dim]
        transposed_edge_links = raw_edge_links[:,:,:2]
        # transpose edge links
        edge_links = transposed_edge_links.permute(0, 2, 1)
        return nodes, edges, edge_links


class GATPolicyModel(TorchModelV2, nn.Module):
    """ The GATPolicyModel integrates the Graph Attention Network (GAT) [3] into RLlib's TorchModelV2.
    It processes input graph data to produce embeddings, which are then used to inform RL agent actions. 
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a GATPolicyModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the GAT.
                num_layers: The number of layers (including input and output layers) in the GAT.
                num_heads: The number of attention heads in the GAT layers.
        """
        # self.original_space = obs_space.original_space if hasattr(obs_space, "original_space") else obs_space
        self.input_dim = 22  # 72
        self.num_nodes = 14
        self.output_dim = 2 * action_space.shape[-1]
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)
        self.num_heads = model_config.get("num_heads", 1)

        # GAT block
        self.gat = GAT(self.input_dim, self.hidden_dim, self.hidden_dim, 
                       self.num_layers, self.num_heads)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU()
        self.mlp = MLP(in_channels=self.num_heads * self.hidden_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

        # Value Network
        self.value_mlp = MLP(in_channels=self.num_heads * self.hidden_dim,
                             hidden_channels=128, out_channels=1, num_layers=4, 
                             norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data = input_dict['obs']
        # print(data['nodes'].shape)  # debug
        # print(data['adjacency_matrix'].shape)  # debug

        nodes, adjacency_matrix = data['nodes'], data['adjacency_matrix']

        batch_size = nodes.shape[0]

        # convert sparse adjacency to edges indices links
        # edge_links = adjacency_matrix.to_sparse()._indices()[-2:,:]
        # print(f"edges links {edge_links}")
        # print(f"# edges links {edge_links.shape}")

        nodes, adjacency_matrix = nodes.to(torch.float32), adjacency_matrix.to(torch.long)
        # build torch geometric Data object
        data_list = [Data(x=nodes[i,:,:], 
                    edge_index=adjacency_matrix[i,:,:].to_sparse()._indices()[-2:,:]) 
                    for i in range(batch_size)]
        data_batch = Batch.from_data_list(data_list=data_list)

        # forward propagation
        x = self.gat(data_batch.x, data_batch.edge_index) 
        x = torch.stack(torch.split(x, self.num_nodes, dim=0))
        x = self.mean_pool(x, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        gnn_embed = torch.squeeze(x, dim=1)
        out = self.mlp(gnn_embed)
        # out = F.tanh(out)

        # update current value
        self._cur_value = torch.squeeze(self.value_mlp(gnn_embed), dim=1)
        
        return out, state
    
    @override(TorchModelV2)
    def value_function(self) -> TensorType:
        assert self._cur_value is not None, "must call forward() first"
        return self._cur_value


# Feature-Steered Convolutional Network (FeaStNet) model
class FeaStNet(nn.Module):
    """A (translation-invariant) feature-steered convolutional network Model described in [8].
    """

    def __init__(self, input_dim, hidden_dim, output_dim, 
                 num_nodes, num_layers: int=3, heads: int=1):
        super(FeaStNet, self).__init__()
        
        assert num_layers >= 2, "Number of layers must be at least 2."
        
        self.n_nodes = num_nodes

        self.layers = nn.ModuleList()
        self.layers.append(FeaStConv(input_dim, hidden_dim, heads=heads, add_self_loops=False))  # input layer
        for _ in range(num_layers - 2):
            self.layers.append(FeaStConv(hidden_dim, hidden_dim, heads=heads, add_self_loops=False))  # add hidden layers
        self.layers.append(FeaStConv(hidden_dim, output_dim, heads=heads, add_self_loops=False))  # output layer

        # self.bn = BatchNorm(in_channels=hidden_dim)  # batch normalization
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x, edge_index):
        # if no edges are present in the graph create random ones.
        # This is to bypass the initialization of the loss with a 
        # dummy batch of data that could contain no edges and raise 
        # an error.
        if edge_index.shape[-1] == 0:
            new_random_edge_index = torch.randint(
                0, 
                self.n_nodes, 
                (2, self.n_nodes)
            )
            for i, layer in enumerate(self.layers):
                x = layer(x, new_random_edge_index)
                # apply activation and dropout to all but the last layer
                if i < len(self.layers) - 1:
                    # x = self.bn(x)
                    x = self.relu(x)
                    x = self.dropout(x)

        else:
            for i, layer in enumerate(self.layers):
                # print(edge_index)  # debug
                x = layer(x, edge_index)
                # apply activation and dropout to all but the last layer
                if i < len(self.layers) - 1:
                    # x = self.bn(x)
                    x = self.relu(x)
                    x = self.dropout(x)
        return x

class FeaStPolicyModel(TorchModelV2, nn.Module):
    """ The FeaStPolicyModel integrates the (translation-invariant) feature-steered 
    convolutional network described in [8] into RLlib's TorchModelV2. It processes
    input graph data to produce embeddings, which are then used to inform RL agent actions. 
    """

    def __init__(self, 
                 obs_space: gym.spaces.Space,
                 action_space: gym.spaces.Space,
                 num_outputs: Optional[int], 
                 model_config: ModelConfigDict, 
                 name: str):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        """Initializes a FeaStPolicyModel.

        Args:
            obs_space: The observation space which describes the format of the input features.
            action_space: The action space which describes the possible actions that can be taken.
            num_outputs: The number of output units.
            model_config: A dictionary containing model-specific configuration parameters.
            name: A unique name for the model.

            Inside model_config:
                hidden_dim: The dimension of the hidden layer(s) in the FeaStNet.
                num_layers: The number of layers (including input and output layers) in the FeaStNet.
                num_heads: The number of attention heads in the FeaStNet layers.
        """
        
        # self.original_space = obs_space.original_space if hasattr(obs_space, "original_space") else obs_space
        self.input_dim = 6  # 22 # 72
        self.num_nodes = 2  # 14
        self.output_dim = 2 * action_space.shape[-1]
        self.hidden_dim = model_config.get("hidden_dim", 64)
        self.num_layers = model_config.get("num_layers", 3)
        self.num_heads = model_config.get("num_heads", 1)

        # FeaStNet Room block
        self.room_feast = FeaStNet(self.input_dim, self.hidden_dim, self.hidden_dim, 
                              self.num_nodes, self.num_layers, self.num_heads)
        
        self.vtx_input_dim = 2
        self.vtx_num_nodes = 200
        # FeaStNet Vertex block
        self.vertex_feast = FeaStNet(self.vtx_input_dim, self.hidden_dim, self.hidden_dim, 
                              self.vtx_num_nodes, self.num_layers, self.num_heads)

        self.mean_pool = MeanAggregation()

        # MLP block
        self.relu = nn.ReLU(inplace=True)
        self.mlp = MLP(in_channels=2*self.hidden_dim, hidden_channels=128, 
                       out_channels=self.output_dim, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

        # Value Network
        self.value_mlp = MLP(in_channels=2*self.hidden_dim, hidden_channels=128, 
                       out_channels=1, num_layers=4, 
                       norm=None, act=self.relu, plain_last=True)

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # data = restore_original_dimensions(input_dict["obs_flat"], self.obs_space.original_space, "torch")
        data = input_dict['obs']
        # print(data['nodes'].shape)  # debug
        # print(data['adjacency_matrix'].shape)  # debug

        # Preprocess room based graph data
        nodes, adjacency_matrix = data['nodes'], data['adjacency_matrix']

        batch_size = nodes.shape[0]

        # convert sparse adjacency to edges indices links
        # edge_links = adjacency_matrix.to_sparse()._indices()[-2:,:]
        # print(f"edges links {edge_links}")
        # print(f"# edges links {edge_links.shape}")

        nodes, adjacency_matrix = nodes.to(torch.float32), adjacency_matrix.to(torch.long)
        # print(f"nodes shape {nodes.shape}")
        # print(f"adjacency matrix shape {adjacency_matrix.shape}")  # debug

        # build torch geometric Data object
        room_list = [Data(x=nodes[i,:,:], 
                    edge_index=adjacency_matrix[i,:,:].nonzero().t().contiguous())  # .to_sparse()._indices()[-2:,:]) 
                    for i in range(batch_size)]
        room_batch = Batch.from_data_list(data_list=room_list)

        # Preprocess vertex based graph data
        vertices, edge_links = data['vertices'], data['edge_links']

        vertices, edge_links = vertices.to(torch.float32), edge_links.to(torch.long)
        # print(f"vertices shape {vertices.shape}")
        # print(f"edge links shape {edge_links.shape}")  # debug

        # build torch geometric Data object
        vertex_list = [Data(x=vertices[i,:,:], edge_index=edge_links[i,:,:]) for i in range(batch_size)]
        vertex_batch = Batch.from_data_list(data_list=vertex_list)

        # forward propagation
        # print(f"x shape {room_batch.x.shape}")
        # print(f"edge index shape {room_batch.edge_index.shape}")  # debug
        x_room = self.room_feast(room_batch.x, room_batch.edge_index) 
        x_room = torch.stack(torch.split(x_room, self.num_nodes, dim=0))
        x_room = self.mean_pool(x_room, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        room_embed = torch.squeeze(x_room, dim=1)

        # print(f"x shape {vertex_batch.x.shape}")
        # print(f"edge index shape {vertex_batch.edge_index.shape}")  # debug
        x_vertex = self.vertex_feast(vertex_batch.x, vertex_batch.edge_index) 
        x_vertex = torch.stack(torch.split(x_vertex, self.vtx_num_nodes, dim=0))
        x_vertex = self.mean_pool(x_vertex, dim=-2)  # reduce |v|*dim_h to 1*dim_h
        vertex_embed = torch.squeeze(x_vertex, dim=1)

        # concat room and vertex based embeddings
        gnn_embed = torch.cat((room_embed, vertex_embed), dim=-1)
        out = self.mlp(gnn_embed)
        # out = F.tanh(out)

        # update current value
        self._cur_value = torch.squeeze(self.value_mlp(gnn_embed), dim=1)
        
        return out, state
    
    @override(TorchModelV2)
    def value_function(self) -> TensorType:
        assert self._cur_value is not None, "must call forward() first"
        return self._cur_value
