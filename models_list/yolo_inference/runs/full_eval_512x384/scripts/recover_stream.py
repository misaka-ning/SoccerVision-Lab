import serial,time
s=serial.Serial('/dev/ttyACM0',115200,timeout=.1,exclusive=True)
# Complete the interrupted disposable input conservatively, then STOP.
count=0; start=time.time()
while count<144 and time.time()-start<90:
 s.write(bytes(256)); time.sleep(.02)
 b=s.read(s.in_waiting or 1)
 if b:
  if set(b)!={65}: print('UNEXPECTED',repr(b),flush=True); break
  count+=len(b)
  if count%16==0: print('ACK',count,flush=True)
else:
 if count==144:
  s.timeout=30
  header=s.readline(); print('HEADER',repr(header),flush=True)
  parts=header.split()
  if parts and parts[0]==b'RESULT':
   n=int(parts[1])+int(parts[2]); data=s.read(n); print('RECEIVED',len(data),s.readline(),flush=True)
   s.write(b'STOP\n'); print('STOP',s.readline(),flush=True)
print('ACK_COUNT',count,flush=True)
s.close()
