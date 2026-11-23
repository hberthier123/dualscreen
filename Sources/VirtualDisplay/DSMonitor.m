#import "DSMonitor.h"

// CoreGraphics exposes these classes on macOS without a public SDK header.
// Resolve them at runtime so the physical-display capture path stays available.
@protocol DSModeAPI
- (id)initWithWidth:(unsigned)width height:(unsigned)height refreshRate:(double)rate;
@end
@protocol DSDisplayAPI
- (id)initWithDescriptor:(id)descriptor;
- (BOOL)applySettings:(id)settings;
- (uint32_t)displayID;
@end

@implementation DSMonitor {
    id<DSDisplayAPI> _monitor;
}
- (instancetype)initWithWidth:(unsigned)width height:(unsigned)height {
    return [self initWithWidth:width height:height retina:NO];
}
- (instancetype)initWithWidth:(unsigned)width height:(unsigned)height retina:(BOOL)retina {
    self = [super init];
    if (!self || width < 320 || height < 240 || width > (retina ? 5120 : 4096) || height > 4096) return nil;
    @try {
        id descriptor = [NSClassFromString(@"CGVirtualDisplayDescriptor") new];
        id settings = [NSClassFromString(@"CGVirtualDisplaySettings") new];
        id<DSModeAPI> modeClass = [NSClassFromString(@"CGVirtualDisplayMode") alloc];
        if (!descriptor || !settings || !modeClass) return nil;
        [descriptor setValue:@"DualScreen" forKey:@"name"];
        [descriptor setValue:dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) forKey:@"queue"];
        [descriptor setValue:@(width) forKey:@"maxPixelsWide"];
        [descriptor setValue:@(height) forKey:@"maxPixelsHigh"];
        [descriptor setValue:@(0x4453) forKey:@"vendorID"];
        [descriptor setValue:@(1) forKey:@"productID"];
        [descriptor setValue:@(1) forKey:@"serialNum"];
        if ([descriptor respondsToSelector:NSSelectorFromString(@"setSerialNumber:")])
            [descriptor setValue:@(1) forKey:@"serialNumber"];
        if (retina) {
            [settings setValue:@YES forKey:@"hiDPI"];
            const CGPoint xy[] = {{0.68,0.32}, {0.265,0.69}, {0.15,0.06}, {0.3127,0.3290}};
            NSArray *keys = @[@"redPrimary", @"greenPrimary", @"bluePrimary", @"whitePoint"];
            for (unsigned i = 0; i < 4; i++)
                [descriptor setValue:[NSValue valueWithBytes:&xy[i] objCType:@encode(CGPoint)] forKey:keys[i]];
        }
        double ppi = retina ? 218.0 : 110.0;
        CGSize size = CGSizeMake(width * 25.4 / ppi, height * 25.4 / ppi);
        [descriptor setValue:[NSValue valueWithBytes:&size objCType:@encode(CGSize)] forKey:@"sizeInMillimeters"];
        id mode = [modeClass initWithWidth:(retina ? width / 2 : width) height:(retina ? height / 2 : height) refreshRate:60];
        if (!mode) return nil;
        [settings setValue:@[mode] forKey:@"modes"];
        _monitor = [(id<DSDisplayAPI>)[NSClassFromString(@"CGVirtualDisplay") alloc] initWithDescriptor:descriptor];
        if (!_monitor || ![_monitor applySettings:settings]) return nil;
        _displayID = [_monitor displayID];
        if (!_displayID) return nil;
    } @catch (NSException *exception) { return nil; }
    return self;
}
@end
