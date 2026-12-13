from collections import deque
import zlib
import numpy as np


class Ring:
    def __init__(self, size):
        self.blocks = deque(maxlen=size)

    def push(self, index, block):
        if self.blocks and index != self.blocks[-1][0]+1:
            raise ValueError('ADC block gap')
        self.blocks.append((index, block, zlib.crc32(block)))

    def read(self, start, stop):
        if not self.blocks or start < self.blocks[0][0] or stop > self.blocks[-1][0]+1:
            raise BufferError('Incomplete event')
        for index, block, crc in self.blocks:
            if start <= index < stop:
                if zlib.crc32(block) != crc:
                    raise ValueError('ADC checksum mismatch')
                yield block
