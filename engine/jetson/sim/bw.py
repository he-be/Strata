import socket, sys, time
if sys.argv[1] == "srv":
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((sys.argv[2], 5999)); s.listen(1)
    c, _ = s.accept(); n = 0
    while True:
        b = c.recv(1 << 20)
        if not b: break
        n += len(b)
    c.sendall(b"ok"); c.close()
else:
    c = socket.create_connection((sys.argv[2], 5999)); buf = b"x" * (1 << 20); t = time.time()
    for _ in range(int(sys.argv[3])): c.sendall(buf)
    c.shutdown(socket.SHUT_WR); c.recv(2); dt = time.time() - t
    print(f"{int(sys.argv[3])} MiB in {dt:.2f} s = {int(sys.argv[3]) * 1.048576 / dt:.1f} MB/s")
