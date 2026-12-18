#ifndef RUM_BRIDGE_H
#define RUM_BRIDGE_H
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN
typedef struct fg_engine RumFGEngine;
RumFGEngine * _Nullable RumFGCreate(id<MTLDevice> device, NSUInteger width, NSUInteger height,
                                    int quality, bool metalFX, bool protectUI, bool fallback);
void RumFGDestroy(RumFGEngine *engine);
void RumFGReset(RumFGEngine *engine);
bool RumFGUsesMetalFX(RumFGEngine *engine);
void RumFGBegin(RumFGEngine *engine, id<MTLCommandBuffer> command, id<MTLTexture> previous, id<MTLTexture> current);
void RumFGGenerate(RumFGEngine *engine, id<MTLCommandBuffer> command, id<MTLTexture> previous, id<MTLTexture> current,
                   id<MTLTexture> output, float phase, float seconds);
bool RumFGValid(RumFGEngine *engine);
NS_ASSUME_NONNULL_END
#endif
