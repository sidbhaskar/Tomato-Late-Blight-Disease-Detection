from libs import *
CLIENT_ID = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data():
    path = f'data/Client{CLIENT_ID}'
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if not os.path.exists(path):
        raise FileNotFoundError(f"Data path {path} not found.")

    train_set = torchvision.datasets.ImageFolder(os.path.join(path, 'train'), transform=transform)
    test_set = torchvision.datasets.ImageFolder(os.path.join(path, 'test'), transform=transform)
    
    print(f"Client {CLIENT_ID} loaded. Classes: {train_set.classes}") 
    
    return (DataLoader(train_set, batch_size=32, shuffle=True),
            DataLoader(test_set, batch_size=32, shuffle=False))

class FlowerClient(NumPyClient):
    def __init__(self, net, train_loader, test_loader):
        self.net = net
        self.train_loader = train_loader
        self.test_loader = test_loader

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        epochs = int(config.get("local_epochs", 1))
        lr = float(config.get("learning_rate", 0.001))
        print(f"Server requested: Epochs={epochs}, LR={lr}")

        self.set_parameters(parameters)
        
        traintest.train(self.net, self.train_loader, epochs=epochs, lr=lr, device=DEVICE)
        
        save_path = f"client{CLIENT_ID}_model.pt"
        torch.save(self.net.state_dict(), save_path)
        print(f" Local model saved to {save_path}")
        
        return self.get_parameters(config={}), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = traintest.test(self.net, self.test_loader, device=DEVICE)
        return float(loss), len(self.test_loader.dataset), {"accuracy": float(accuracy)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server_address", type=str, required=False, help="Server IP like 192.168.1.")
    args = parser.parse_args()

    print(f"--- Starting Client {CLIENT_ID} ---")
    
    if args.server_address:
        SERVER_ADDRESS = args.server_address
    else:
        print("Searching network for Server...")
        found_ip = find_server_ip()
        if found_ip:
            SERVER_ADDRESS = f"{found_ip}:5006"
        else:
            SERVER_ADDRESS = input("Enter Server IP (e.g. 192.168.1.5:5006): ")

    print(f"Server Address: {SERVER_ADDRESS}")

    train_loader, test_loader = load_data()
    net = CNN(num_classes=3).to(DEVICE)
    
    start_client(
        server_address=SERVER_ADDRESS,
        client=FlowerClient(net, train_loader, test_loader).to_client(),
    )