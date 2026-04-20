import os
import socket
import toml
import torch
import csv
import threading
from collections import OrderedDict
from flwr.server import ServerApp, ServerConfig, start_server
from flwr.server.strategy import FedAvg
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays, Metrics
from typing import List, Tuple
from model_ResNet import CNN
import os
os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "0"

# Import the new broadcaster
from server_finder import start_broadcasting_server_ip

CONFIG_FILE = "pyproject.toml"

# Load Config
try:
    config = toml.load(CONFIG_FILE)
    ROUNDS = config["server"]["global_epochs"]
    MIN_CLIENTS = config["server"]["clients"]
except:
    ROUNDS = 5
    MIN_CLIENTS = 2

def update_config_ip():
    # 1. Get local IP
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()

    print(f"Detected Server IP: {ip}")

    # 2. Update pyproject.toml
    try:
        data = toml.load(CONFIG_FILE)
    except FileNotFoundError:
        data = {}

    if "network" not in data:
        data["network"] = {}
    
    data["network"]["server_ip"] = f"{ip}:5006"

    with open(CONFIG_FILE, "w") as f:
        toml.dump(data, f)
    
    return f"{ip}:5006"

def fit_config(server_round: int):
    config = toml.load(CONFIG_FILE)
    return {
        "local_epochs": config["client"]["local_epochs"],
        "learning_rate": config["client"]["learning_rate"],
        "current_round": server_round,
    }

# --- METRIC AGGREGATION ---
def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    if sum(examples) == 0:
        return {"accuracy": 0}
    return {"accuracy": sum(accuracies) / sum(examples)}

# --- STRATEGY ---
class SaveModelAndLogStrategy(FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.net = CNN(num_classes=3)
        self.log_file = "metrics_log.csv"
        
        with open(self.log_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Round", "Round_Avg_Acc", "Round_Avg_Loss"])

    def aggregate_evaluate(self, server_round, results, failures):
        loss_aggregated, metrics_aggregated = super().aggregate_evaluate(server_round, results, failures)
        
        if loss_aggregated is not None and metrics_aggregated is not None:
            accuracy = metrics_aggregated.get("accuracy", 0.0)
            print(f"Round {server_round} - Loss: {loss_aggregated:.4f}, Accuracy: {accuracy:.4f}")
            
            with open(self.log_file, "a", newline='') as f:
                writer = csv.writer(f)
                writer.writerow([server_round, accuracy, loss_aggregated])
                
        return loss_aggregated, metrics_aggregated

    def aggregate_fit(self, server_round, results, failures):
        agg_params, agg_metrics = super().aggregate_fit(server_round, results, failures)
        
        if agg_params is not None:
            print(f"Saving Global Model for Round {server_round}...")
            params_ndarrays = parameters_to_ndarrays(agg_params)
            params_dict = zip(self.net.state_dict().keys(), params_ndarrays)
            state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
            
            self.net.load_state_dict(state_dict, strict=True)
            torch.save(self.net.state_dict(), "global_model.pt")
            
        return agg_params, agg_metrics

if __name__ == "__main__":
    # 1. Start Auto-Discovery
    stop_broadcast = threading.Event()
    broadcast_thread = threading.Thread(
        target=start_broadcasting_server_ip, 
        args=(stop_broadcast,),
        daemon=True
    )
    broadcast_thread.start()

    SERVER_ADDRESS = update_config_ip()
    
    # 2. Load Model
    net = CNN(num_classes=3)
    if os.path.exists("global_model.pt"): 
        print("Loading weights from 'global_model.pt'...")
        state_dict = torch.load("global_model.pt")
        net.load_state_dict(state_dict)
    else:
        print("No existing model found. Starting fresh.")

    initial_params = ndarrays_to_parameters(
        [val.cpu().numpy() for _, val in net.state_dict().items()]
    )

    strategy = SaveModelAndLogStrategy(
        min_fit_clients=MIN_CLIENTS,
        min_available_clients=MIN_CLIENTS,
        initial_parameters=initial_params,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=fit_config,  # Sends config to clients
    )
    
    print(f"Starting Server for {ROUNDS} rounds at {SERVER_ADDRESS}...")
    try:
        start_server(
            server_address="0.0.0.0:5006",
            config=ServerConfig(num_rounds=ROUNDS),
            strategy=strategy
        )
    except KeyboardInterrupt:
        stop_broadcast.set()
        print("Server stopped.")