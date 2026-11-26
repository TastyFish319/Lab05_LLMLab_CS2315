# My Answers to the Problems in This Assignment

## 2.1 Understanding Unicode

### (a)

`chr(0)` returns the Unicode null character.

### (b)

Calling its `__repr__()` gets the return `'\x00'`, while printing it directly displays no visible character. 

### (c)

This character will display as `'\x00'` in the text's string representation, but won't display any visible character when printed. 

## 2.2 Unicode Encodings

### (a)

UTF-8 is generally more space-efficient for text containing many ASCII characters, as it uses only one byte per ASCII character, whereas UTF-16 and UTF-32 use at least two and four bytes, respectively.

### (b)

The input byte string b'\xe6\x88\x91\xe6\x98\xaf\xe4\xba\xba', which represents "我是人", raises a UnicodeDecodeError. 

```python
Traceback (most recent call last):
  File "<python-input-1>", line 1, in <module>
    decode_utf8_bytes_to_str_wrong("我是人".encode("utf-8"))
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<python-input-0>", line 2, in decode_utf8_bytes_to_str_wrong
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
                    ~~~~~~~~~~~~~~~~~^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe6 in position 0: unexpected end of data
```

This is because the function attempts to decode each byte separately, whereas non-ASCII characters may require multiple bytes that must be decoded together.

### (c)

The byte sequence b'\xe6\x88' is invalid UTF-8 because 0xe6 indicates the start of a three-byte sequence, but only one continuation byte (0x88) is provided.
