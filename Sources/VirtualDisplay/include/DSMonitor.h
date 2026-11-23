#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
NS_ASSUME_NONNULL_BEGIN
@interface DSMonitor : NSObject
@property(nonatomic, readonly) uint32_t displayID;
- (nullable instancetype)initWithWidth:(unsigned)width height:(unsigned)height;
- (nullable instancetype)initWithWidth:(unsigned)width height:(unsigned)height retina:(BOOL)retina;
@end
NS_ASSUME_NONNULL_END
