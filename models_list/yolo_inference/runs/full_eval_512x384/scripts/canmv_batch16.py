# EXPECTED and D are provided by the host. Keep the KModel loaded for the batch.
for idx,expected_sha in EXPECTED:
    path=D+'/'+str(idx)
    f=open(path+'.z','rb')
    decoder=deflate.DeflateIO(f,deflate.ZLIB)
    raw=decoder.read(); decoder.close(); f.close()
    assert len(raw)==589824
    sha=ubinascii.hexlify(hashlib.sha256(raw).digest()).decode()
    assert sha==expected_sha
    arr=np.frombuffer(raw,dtype=np.uint8).reshape((1,3,384,512))
    inp=nn.from_numpy(arr); kpu.set_input_tensor(0,inp); kpu.run()
    det=kpu.get_output_tensor(0).to_numpy(); seg=kpu.get_output_tensor(1).to_numpy()
    boxes=decode(det[0],512,384); packed,positive=pack_mask(seg)
    record={'width':512,'height':384,'input_sha256':sha,'detections':[{'label':LABELS[c],'score':s,'box_xyxy':b} for c,s,b in boxes],'mask_positive':positive}
    with open(path+'.json','w') as out: ujson.dump(record,out)
    with open(path+'.mask','wb') as out: out.write(packed)
    os.remove(path+'.z')
    del raw,arr,inp,det,seg,packed,boxes,record,decoder,f
    gc.collect()
    print('INFERRED '+str(idx))
print('BATCH_INFERENCE_DONE')
