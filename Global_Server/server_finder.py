import socket
import time

BROADCAST_PORT = 5005  
MAGIC_MESSAGE = b"MAHUA_FL_SERVER_HERE"

def start_broadcasting_server_ip(stop_event):

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    
    print(f"Broadcasting Server IP on port {BROADCAST_PORT}...")
    
    while not stop_event.is_set():
        try:
            sock.sendto(MAGIC_MESSAGE, ('<broadcast>', BROADCAST_PORT))
            time.sleep(2)
        except Exception as e:
            print(f"Broadcast error: {e}")
            time.sleep(2)
    sock.close()

def find_server_ip():

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(('', BROADCAST_PORT))
        print(f"Looking for Server signal on port {BROADCAST_PORT}...")
        sock.settimeout(30) 
        
        while True:
            data, addr = sock.recvfrom(1024)
            if data == MAGIC_MESSAGE:
                server_ip = addr[0]
                print(f"Found Server at: {server_ip}")
                return server_ip
            
    except socket.timeout:
        print("Could not find server automatically.")
        return None
    except Exception as e:
        print(f"Discovery error: {e}")
        return None
    finally:
        sock.close()