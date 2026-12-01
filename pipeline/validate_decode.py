"""Strict text/token validation, including proven UTF-8 truncation at token limit."""
import codecs,json,hashlib

def validate_saved_decode(tok,raw):
 ids=raw['token_ids'];text=raw['response']
 decoded=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
 if decoded==text:return {'kind':'exact','token_count':len(ids)}
 assert raw['finish_reason']=='length','Decode mismatch on non-cutoff output'
 backend=json.loads(tok.backend_tokenizer.to_str())
 assert backend['decoder']['type']=='ByteLevel','Unvalidated tokenizer decoder'
 bs=list(range(ord('!'),ord('~')+1))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
 for b in range(256):
  if b not in bs:bs.append(b);cs.append(256+n);n+=1
 reverse=dict(zip(map(chr,cs),bs));special=set(tok.all_special_ids)
 buf=bytes(reverse[c] for i in ids if i not in special for c in tok.convert_ids_to_tokens(i))
 decoder=codecs.getincrementaldecoder('utf-8')('replace');stream=decoder.decode(buf,final=False);pending,_=decoder.getstate()
 assert pending and len(pending)<=3,'No incomplete final UTF-8 character'
 assert buf.decode('utf-8','replace')==decoded,'Byte decoder does not reproduce tokenizer'
 assert stream==text,'Mismatch exceeds unfinished final UTF-8 character'
 assert decoder.decode(b'',final=True)=='\ufffd','Unexpected final byte behavior'
 return {'kind':'verified_incomplete_utf8_at_length_limit','token_count':len(ids),'pending_bytes_hex':pending.hex(),'response_sha256':hashlib.sha256(text.encode()).hexdigest(),'decoded_sha256':hashlib.sha256(decoded.encode()).hexdigest()}
