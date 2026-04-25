#!/usr/bin/env python3
import torch
import argparse
from torch import nn, optim
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.nn import GCNConv
from sklearn.metrics import roc_auc_score

class GNNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        return x

class LinkPredictor(nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.lin1 = nn.Linear(hidden_channels * 2, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, 1)

    def forward(self, z, edge_label_index):
        src, dst = edge_label_index
        h = torch.cat([z[src], z[dst]], dim=1)
        h = self.lin1(h).relu()
        return torch.sigmoid(self.lin2(h)).view(-1)

def load_splits(data_path, val_ratio=0.1, test_ratio=0.1):
    data = torch.load(data_path, weights_only=False)
    splitter = RandomLinkSplit(
        is_undirected=True,
        split_labels=True,
        add_negative_train_samples=True,
        num_val=val_ratio,
        num_test=test_ratio
    )
    return splitter(data)  # returns (train_data, val_data, test_data)

def train_epoch(encoder, predictor, data, optimizer, criterion, device):
    encoder.train(); predictor.train()
    optimizer.zero_grad()
    z = encoder(data.x.to(device), data.edge_index.to(device))
    pred = predictor(z, data.edge_label_index.to(device))
    loss = criterion(pred, data.edge_label.to(device))
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def eval_auc(encoder, predictor, data, device):
    encoder.eval(); predictor.eval()
    z = encoder(data.x.to(device), data.edge_index.to(device))
    pred = predictor(z, data.edge_label_index.to(device)).cpu()
    labels = data.edge_label.cpu()
    return roc_auc_score(labels, pred)

if __name__=='__main__':
    p = argparse.ArgumentParser("Train DDI link-prediction GNN")
    p.add_argument('--data',   default='ddi_data.pt')
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr',     type=float, default=1e-3)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data, val_data, test_data = load_splits(args.data)

    # Move splits to device
    train_data = train_data.to(device)
    val_data   = val_data.to(device)
    test_data  = test_data.to(device)

    # Build models
    encoder   = GNNEncoder(train_data.num_node_features, args.hidden).to(device)
    predictor = LinkPredictor(args.hidden).to(device)
    optimizer = optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=args.lr
    )
    criterion = nn.BCELoss()

    print("Epoch |     Loss    | Train AUC | Val AUC | Test AUC")
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(encoder, predictor, train_data, optimizer, criterion, device)
        tr_auc = eval_auc(encoder, predictor, train_data, device)
        v_auc  = eval_auc(encoder, predictor, val_data,   device)
        te_auc = eval_auc(encoder, predictor, test_data,  device)
        print(f"{epoch:5d} | {loss:11.4f} | {tr_auc:.4f}    | {v_auc:.4f}   | {te_auc:.4f}")

    # Save
    torch.save(encoder.state_dict(),   'ddi_encoder.pt')
    torch.save(predictor.state_dict(), 'ddi_predictor.pt')
    print("Saved: ddi_encoder.pt, ddi_predictor.pt")
